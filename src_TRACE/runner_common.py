"""Paired reproducible EV-count and charging-slot-quota experiments."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
from fractions import Fraction
from time import perf_counter

from .baselines import initial_allocation, minimum_cost
from .preferred_coalition import pcl, pcd, pcg, SOURCE
from .evaluate import evaluate
from .initialize import generate_scenario
from .trace import trace
from .v2v_dis import v2v_discs, SOURCE as V2V_SOURCE

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / 'results'
METHODS = ('PCL', 'PCD', 'PCG', 'V2VDisCS', 'OPTIMAL', 'OPTIMAL_DISTANCE', 'TRACE')


def occupancy_value(value):
    """Accept an exact fraction or decimal, avoiding occupancy rounding drift."""
    try:
        ratio = Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise argparse.ArgumentTypeError('occupancy must be a fraction or decimal, e.g. 5/6 or 0.8') from exc
    if not 0 < ratio <= 1:
        raise argparse.ArgumentTypeError('occupancy must be greater than 0 and at most 1')
    return ratio


def experiment_setting(sweep, value, opts):
    if sweep == 'EV':
        return value, opts.q
    if sweep == 'q':
        return opts.ev, value
    count = opts.occupancy * opts.stations * value
    if count.denominator != 1:
        raise ValueError(f'q={value} needs {count} EVs: choose occupancy/stations/quota values giving an integer EV count')
    return int(count), value


def _save_instance(path, scenario, outputs):
    payload = dict(seed=scenario.seed, metadata=scenario.metadata,
        distances_km=scenario.distances, travel_minutes=scenario.travel_times,
        charging_parameters=scenario.charging, v2v_inputs=scenario.v2v_inputs,
        slots=[dict(point=slot[0], index=slot[1], availability_minutes=value)
               for slot, value in sorted(scenario.availability.items())],
        initial={ev: list(slot) for ev, slot in scenario.initial.items()},
        allocations={name: {ev: list(slot) for ev, slot in allocation.slots.items()}
                     for name, allocation, _ in outputs},
        baseline_details={name: dict(
            raw_slots={ev: list(slot) for ev, slot in allocation.details['raw_slots'].items()},
            fallback_slots={ev: list(slot) for ev, slot in allocation.details['fallback_slots'].items()},
            raw_coalitions=allocation.details['raw_coalitions'], stats=allocation.stats)
            for name, allocation, _ in outputs if 'raw_slots' in allocation.details})
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')


def _summarize(rows, path):
    groups = {}
    for row in rows:
        groups.setdefault((row['sweep_value'], row['method']), []).append(row)
    fields = ['sweep_value', 'method', 'runs', 'metric', 'mean', 'standard_error']
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for (value, method), group in groups.items():
            for metric in ('mean_start_minutes', 'total_start_minutes', 'runtime_ms', 'pipeline_runtime_ms',
                           'gap_to_optimal_minutes', 'gap_to_distance_optimal_minutes',
                           'raw_assigned_evs', 'fallback_assigned_evs'):
                values = [row[metric] for row in group if row[metric] != '']
                if values:
                    writer.writerow(dict(sweep_value=value, method=method, runs=len(values),
                        metric=metric, mean=statistics.mean(values),
                        standard_error=statistics.stdev(values) / math.sqrt(len(values))
                        if len(values) > 1 else 0))


def run_experiment(sweep, argv=None):
    if sweep not in ('EV', 'q', 'q_occupancy'):
        raise ValueError('Only EV, q, and q_occupancy sweeps are supported')
    parser = argparse.ArgumentParser(description=f'Compare TRACE and direct allocation baselines varying {sweep}.')
    parser.add_argument('--values', nargs='+', type=int,
                        default=[25, 50, 75, 100] if sweep == 'EV' else [2, 4, 6, 8])
    parser.add_argument('--runs', type=int, default=10)
    parser.add_argument('--ev', type=int, default=50)
    parser.add_argument('--q', type=int, default=5)
    parser.add_argument('--stations', type=int, default=30)
    if sweep == 'q_occupancy':
        parser.add_argument('--occupancy', type=occupancy_value, default=Fraction(5, 6),
                            help='fixed EV/slot occupancy, as a fraction or decimal (default: 5/6)')
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--init', choices=['pcl', 'random'], default='pcl',
                        help='TRACE initial ownership: original PCL plus nearest-slot completion (default), or random slots')
    parser.add_argument('--base-file', default='jd200_1')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--synthetic', action='store_true', help='use synthetic locations instead of CSV matrices')
    parser.add_argument('--time-scale', type=float, default=1.0)
    parser.add_argument('--distance-scale', type=float, default=1.0)
    parser.add_argument('--max-wait-minutes', type=float, default=15.0,
                        help='slot availability upper bound in minutes, from 1 to 15 (default: 15)')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--no-plots', action='store_true')
    opts = parser.parse_args(argv)
    if any(x < 1 for x in [opts.runs, opts.ev, opts.q, opts.stations, *opts.values]):
        parser.error('runs, EV counts, quotas, stations and sweep values must be positive')
    if len(set(opts.values)) != len(opts.values):
        parser.error('sweep values must be unique')
    if any(not math.isfinite(x) or x <= 0 for x in (opts.time_scale, opts.distance_scale)):
        parser.error('matrix scales must be finite and positive')
    if not math.isfinite(opts.max_wait_minutes) or not 1 <= opts.max_wait_minutes <= 15:
        parser.error('max-wait-minutes must be between 1 and 15')
    settings = []
    for value in opts.values:
        try:
            n, q = experiment_setting(sweep, value, opts)
        except ValueError as exc:
            parser.error(str(exc))
        if n > opts.stations * q:
            parser.error(f'EV={n}, q={q}: every EV needs an initial slot; increase stations or q')
        settings.append(dict(value=value, ev_count=n, slots_per_point=q,
                             total_slots=opts.stations * q, occupancy=n / (opts.stations * q)))
    if sweep == 'q_occupancy' and not opts.synthetic:
        with (opts.data_dir / f'combined_data_{opts.base_file}.csv').open(newline='') as stream:
            records = list(csv.DictReader(stream))
        available_ev = sum(row['type'] == 'c' for row in records)
        available_cp = sum(row['type'] == 'f' for row in records)
        if max(setting['ev_count'] for setting in settings) > available_ev or opts.stations > available_cp:
            parser.error(f'dataset supports at most {available_ev} EVs and {available_cp} charging points; reduce settings or use --synthetic')
    output = opts.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    instances = output / f'instances_{sweep}'
    instances.mkdir(exist_ok=True)
    config = {key: str(value) if isinstance(value, (Path, Fraction)) else value
              for key, value in vars(opts).items()}
    methods = METHODS if opts.init == 'pcl' else ('INITIAL',) + METHODS
    config.update(sweep=sweep, methods=methods, settings=settings,
                  occupancy_policy='exact integer EV count; no rounding' if sweep == 'q_occupancy' else 'varies by setting',
                  coalition_source=SOURCE,
                  v2v_source=V2V_SOURCE,
                  v2v_scoring="original weighted normalized price, reliability=1, positive rate, floored travel, charge=1",
                  v2v_random_inputs="price/network seed+4000000, weights seed+5000000; normalized Python uniform draws",
                  v2v_price_ranges="regular in-network [0.2,0.25], partner [0.3,0.45]; fast in-network [0.4,0.5], partner [0.5,0.7]",
                  coalition_objectives=dict(PCD='maximum charging energy in energy/deadline order',
                      PCG='energy/deadline greedy with cumulative deadline tests',
                      PCL='original feasible/infeasible coalition utility with swaps and removals'),
                  baseline_completion='preserve raw matches; unmatched EV-ID order, nearest free slot by distance',
                  baseline_slot_mapping='selector output order to slot index order; no availability optimization',
                  charging_parameters='upstream EV ranges, seed+3000000; point rates 1 or 2, point free time 0',
                  pcd_corrections='explicit count state and preserved skip states',
                  objective='min sum max(travel, slot availability)',
                  time_unit='minutes', runtime_unit='milliseconds',
                  preference='distance only; point ID breaks ties',
                  availability=f'uniform [1, {opts.max_wait_minutes:g}] minutes, fixed per instance; independent of travel maximum',
                  participation='all EVs', initialization='PCL_NEAREST_COMPLETION' if opts.init == 'pcl' else 'random slots without replacement',
                  runtime_ms='method only; TRACE excludes initialization',
                  pipeline_runtime_ms='TRACE includes PCL initialization when selected; other methods equal runtime_ms')
    (output / f'config_varying_{sweep}.json').write_text(json.dumps(config, indent=2) + '\n')
    csv_path = output / f'results_varying_{sweep}.csv'
    rows = []
    with csv_path.open('w', newline='') as stream:
        writer = None
        for value in opts.values:
            n, q = experiment_setting(sweep, value, opts)
            for run in range(opts.runs):
                seed = opts.seed + run
                scenario = generate_scenario(n, opts.stations, q, seed, opts.base_file,
                    opts.data_dir, opts.time_scale, opts.distance_scale, opts.synthetic,
                    max_wait_minutes=opts.max_wait_minutes)
                if sweep == 'q_occupancy':
                    scenario.metadata.update(target_occupancy=str(opts.occupancy),
                                             occupancy=n / (opts.stations * q))
                start = perf_counter()
                pcl_output = pcl(scenario)
                pcl_ms = (perf_counter() - start) * 1000
                initialization_ms = 0.0
                if opts.init == 'pcl':
                    scenario = scenario.with_initial(pcl_output, 'PCL_NEAREST_COMPLETION')
                    initialization_ms = pcl_ms
                outputs = [('PCL', pcl_output, pcl_ms)]
                if opts.init == 'random':
                    outputs.insert(0, ('INITIAL', initial_allocation(scenario), 0.0))
                algorithms = (('PCD', pcd), ('PCG', pcg), ('V2VDisCS', v2v_discs), ('OPTIMAL', minimum_cost),
                              ('OPTIMAL_DISTANCE', lambda s: minimum_cost(s, distance_restricted=True)),
                              ('TRACE', trace))
                for name, algorithm in algorithms:
                    start = perf_counter()
                    allocation = algorithm(scenario)
                    elapsed = (perf_counter() - start) * 1000
                    scenario.validate_allocation(allocation)
                    outputs.append((name, allocation, elapsed))
                measurements = {name: evaluate(scenario, allocation)
                                for name, allocation, _ in outputs}
                optimum = measurements['OPTIMAL']['total_start_minutes']
                restricted = measurements['OPTIMAL_DISTANCE']['total_start_minutes']
                for name, allocation, elapsed in outputs:
                    metrics = measurements[name]
                    gap = metrics['total_start_minutes'] - optimum
                    if gap < -1e-7:
                        raise RuntimeError(f'{name} beats the global optimum')
                    restricted_gap = ''
                    if name in ('INITIAL', 'OPTIMAL_DISTANCE', 'TRACE') or (name == 'PCL' and opts.init == 'pcl'):
                        scenario.validate_allocation(allocation, distance_restricted=True)
                        restricted_gap = metrics['total_start_minutes'] - restricted
                        if restricted_gap < -1e-7:
                            raise RuntimeError(f'{name} beats the distance-restricted optimum')
                        restricted_gap = max(0, restricted_gap)
                    row = dict(sweep=sweep, sweep_value=value, run=run + 1, seed=seed,
                        method=name, ev_count=n, stations=opts.stations, slots_per_point=q,
                        occupancy=n / (opts.stations * q),
                        max_travel_minutes=scenario.metadata['max_travel_minutes'],
                        availability_cap_minutes=opts.max_wait_minutes,
                        runtime_ms=elapsed, initialization=scenario.metadata['initialization'],
                        initialization_ms=initialization_ms,
                        initialization_fallback_evs=pcl_output.stats['fallback_assigned_evs'] if opts.init == 'pcl' else 0,
                        pipeline_runtime_ms=elapsed + (initialization_ms if name == 'TRACE' else 0.0),
                        **metrics,
                        gap_to_optimal_minutes=max(0, gap),
                        gap_to_optimal_percent=100 * max(0, gap) / optimum if optimum else 0,
                        gap_to_distance_optimal_minutes=restricted_gap,
                        raw_assigned_evs=allocation.stats.get('raw_assigned_evs', ''),
                        raw_unassigned_evs=allocation.stats.get('raw_unassigned_evs', ''),
                        fallback_assigned_evs=allocation.stats.get('fallback_assigned_evs', ''),
                        raw_energy_kwh=allocation.stats.get('raw_energy_kwh', ''),
                        raw_coalition_utility=allocation.stats.get('raw_coalition_utility', ''),
                        proposal_rounds=allocation.stats.get('proposal_rounds', 0),
                        proposals=allocation.stats.get('proposals', 0),
                        coalition_updates=allocation.stats.get('coalition_updates', 0),
                        rounds=allocation.stats.get('rounds', 0),
                        real_cycles=allocation.stats.get('real_cycles', 0),
                        virtual_cycles=allocation.stats.get('virtual_cycles', 0))
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    rows.append(row)
                _save_instance(instances / f'value_{value}_seed_{seed}.json', scenario, outputs)
                stream.flush()
                print(f'{sweep}={value}, run={run+1}/{opts.runs}: '
                      f"PCL sum={measurements['PCL']['total_start_minutes']:.3f} min, "
                      f"TRACE sum={measurements['TRACE']['total_start_minutes']:.3f} min, "
                      f"OPTIMAL sum={measurements['OPTIMAL']['total_start_minutes']:.3f} min", flush=True)
    _summarize(rows, output / f'summary_varying_{sweep}.csv')
    if not opts.no_plots:
        from tools.plot_TRACE import plot_all
        plot_all(output, sweep)
    return csv_path
