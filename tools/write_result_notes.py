"""Generate current analysis, reproduction notes, and LaTeX tables from results."""
import argparse
from collections import defaultdict
import csv
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import statistics


def _table(caption, label, rows):
    return '\n'.join([
        r'\begin{table*}[t]', r'\centering', r'\footnotesize',
        r'\caption{' + caption + '}', r'\label{' + label + '}',
        r'\begin{tabular}{p{0.30\textwidth}p{0.64\textwidth}}', r'\hline',
        r'\textbf{Parameter} & \textbf{Configuration} \\', r'\hline',
        *[key + ' & ' + value + r' \\' for key, value in rows],
        r'\hline', r'\end{tabular}', r'\end{table*}', ''])


def write_notes(folder):
    folder = Path(folder).resolve()
    destination = folder.parent
    configs, groups, rows = {}, {}, {}
    sweeps = ['EV', 'q']
    if (folder / 'config_varying_q_occupancy.json').exists():
        sweeps.append('q_occupancy')
    for sweep in sweeps:
        configs[sweep] = json.loads((folder / f'config_varying_{sweep}.json').read_text())
        with (folder / f'results_varying_{sweep}.csv').open(newline='') as stream:
            rows[sweep] = list(csv.DictReader(stream))
        groups[sweep] = defaultdict(dict)
        for row in rows[sweep]:
            groups[sweep][int(row['sweep_value']), int(row['seed'])][row['method']] = row
            assert math.isclose(float(row['mean_start_minutes']),
                                float(row['mean_travel_minutes']) + float(row['mean_wait_after_arrival_minutes']),
                                abs_tol=1e-9)
    caps = {c['max_wait_minutes'] for c in configs.values()}
    if len(caps) != 1 or not 1 <= next(iter(caps)) <= 15:
        raise ValueError('Reports require one shared availability cap in [1, 15]')
    cap = next(iter(caps))
    evcfg, qcfg = configs['EV'], configs['q']
    all_groups = [group for by_sweep in groups.values() for group in by_sweep.values()]
    mean = statistics.mean
    cost = lambda group, method: float(group[method]['total_start_minutes'])
    mean_cost = lambda selected, method: mean(cost(group, method) for group in selected)
    all_rows = [row for sweep_rows in rows.values() for row in sweep_rows]
    plot_count = 4 + 3 * (len(sweeps) - 1)
    signatures = set()
    for sweep in sweeps:
        for value, seed in groups[sweep]:
            snapshot = json.loads((folder / f'instances_{sweep}' / f'value_{value}_seed_{seed}.json').read_text())
            inputs = {key: snapshot[key] for key in ('distances_km', 'travel_minutes', 'charging_parameters',
                                                     'initial', 'slots', 'v2v_inputs')}
            signatures.add(hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest())
    outcomes = {'improved': 0, 'tied': 0, 'worsened': 0}
    for group in all_groups:
        difference = cost(group, 'TRACE') - cost(group, 'PCL')
        outcomes['improved' if difference < -1e-8 else 'worsened' if difference > 1e-8 else 'tied'] += 1

    analysis = f'''TRACE: SEPARATE SWEEPS AND COMBINED IMPROVEMENTS
=====================================================

Automatically computed from {folder.name}/results_varying_*.csv.
This report describes ONLY the current capped-availability experiments and
supersedes all earlier numerical improvement and waiting-time estimates.

MODEL AND THE MAXIMUM VERSUS SUM DISTINCTION

For EV i assigned to point j, slot k, the algorithm and evaluator use:
    C_i = max(t_d[i,j], t_w[j,k]).
The total objective is J = sum_i C_i over all EVs.

Here t_w is the slot's availability measured from scenario time zero. It is
sampled uniformly from [1, {cap:g}] minutes, fixed per instance and shared by all
methods. Its upper bound no longer depends on maximum travel time. This caps
availability, and therefore waiting after arrival, at {cap:g} minutes. It does
not cap travel time or total time until charging starts.

Waiting AFTER arrival is a different quantity:
    waiting_after_arrival_i = max(0, t_w[j,k] - t_d[i,j]).
Thus the following is an EXACT IDENTITY, not a change of objective:
    max(travel, availability) = travel + max(0, availability - travel).
We do not add travel time to slot availability. Examples:
    travel=10, availability=5: start=10; waiting after arrival=0 (not start=15).
    travel=3, availability=8: start=8; waiting after arrival=5 (not start=11).

MEAN TIME PER EV

Each scenario's mean_start_minutes is J/N, the average per EV. Each plotted
point averages that value over the seeded runs; total_start_minutes instead
averages the scenario totals. Error bars show one standard error over runs.

BASELINES AND INITIALIZATION

PCD, PCG, and PCL retain original energy/SLA objectives, followed by nearest-free-
slot completion for unmatched EVs. Raw matches are preserved. Completed PCL is
TRACE's initial allocation. All costs include every EV, including fallback EVs.
V2VDisCS uses the original weighted-score rule and the same nearest-slot
completion. Its seeded tariffs and per-EV weights are saved in each snapshot.
The legends use PCL, PCD, PCG, and V2VDisCS. These baselines do not minimize
our objective, and completion can override original battery/SLA restrictions.

HOW IMPROVEMENT IS CALCULATED

For scenario s and baseline B:
    I_s(B) = 100 * (J_s(B) - J_s(TRACE)) / J_s(B).
Mean scenario improvement averages I_s equally over the selected scenarios.
Pooled-total improvement takes 100 * (sum J_B - sum J_TRACE) / sum J_B.
These are different statistics; larger-cost scenarios have more weight in the
pooled statistic. Old percentages from the uncapped experiments are obsolete.
At each parameter value, reduction of mean totals equals pooled improvement
over that value's runs and directly describes the mean-total-cost plot.
Positive percentages mean lower TRACE cost; negative percentages mean higher
TRACE cost. Benefits are relative to each original-policy baseline plus its
completion, never to an average of different baseline costs.
'''
    baseline_order = ('PCL', 'PCG', 'PCD', 'V2VDisCS')

    def benefit(selected, baseline):
        paired = mean(100 * (1 - cost(g, 'TRACE') / cost(g, baseline)) for g in selected)
        pooled = 100 * (1 - sum(cost(g, 'TRACE') for g in selected)
                       / sum(cost(g, baseline) for g in selected))
        return paired, pooled

    improvements = {}
    sweep_benefits = {}
    tables = {}
    reductions = {}
    for sweep in sweeps:
        heading = {'EV': 'EV COUNT', 'q': 'SLOTS PER POINT (FIXED EV COUNT)',
                   'q_occupancy': 'QUOTA AND EV COUNT (FIXED OCCUPANCY)'}[sweep]
        cfg = configs[sweep]
        sweep_groups = list(groups[sweep].values())
        scenario_count = len(sweep_groups)
        fixed = (f"{cfg['stations']} points, {cfg['q']} slots/point; "
                 f"{cfg['stations'] * cfg['q']} physical slots" if sweep == 'EV' else
                 f"{cfg['stations']} points, {cfg['ev']} EVs" if sweep == 'q' else
                 f"{cfg['stations']} points; occupancy={cfg['occupancy']}; N=occupancy*points*q exactly")
        analysis += (f'\n{heading} EXPERIMENT: SEPARATE ANALYSIS\n'
                     + '=' * 60 + '\n'
                     + f"Varied values: {cfg['values']}. Fixed: {fixed}.\n"
                     + f"{cfg['runs']} runs per value; {scenario_count} scenarios; "
                     + f"{len(rows[sweep])} method-result rows.\n"
                     + f"Slot availability: uniform [1, {cap:g}] minutes.\n")
        if sweep == 'q_occupancy':
            analysis += '\nQuota   EV count   Total slots   Occupancy (%)\n'
            for setting in cfg['settings']:
                analysis += (f"{setting['slots_per_point']:5d}{setting['ev_count']:11d}"
                             f"{setting['total_slots']:14d}{100*setting['occupancy']:16.2f}\n")
            analysis += ('Mean cost per EV is the useful scale-normalized comparison here.\n'
                         'Total cost can rise because EV count grows even at constant occupancy.\n'
                         'This fixes aggregate occupancy, not point samples, per-point SLA demand,\n'
                         'or the dynamic waiting process (availability remains sampled statically).\n')
        lines = ['\nA. MEAN TOTAL START TIME (MINUTES)',
                 'Value       PCL       PCD       PCG  V2VDisCS   OPTIMAL  OPT_DIST     TRACE  vs PCL (%)']
        benefit_lines = ['\nB. REDUCTION OF MEAN TOTAL COST AT EACH VALUE (%)',
                         'Value       vs PCL    vs PCG    vs PCD  vs V2VDisCS']
        paired_lines = ['\nC. MEAN PAIRED SCENARIO IMPROVEMENT AT EACH VALUE (%)',
                        'Value       vs PCL    vs PCG    vs PCD  vs V2VDisCS']
        markdown = ['| Value | PCL | PCD | PCG | V2VDisCS | OPTIMAL | OPTIMAL_DISTANCE | TRACE |',
                    '|---|---:|---:|---:|---:|---:|---:|---:|']
        reductions[sweep] = []
        for value in configs[sweep]['values']:
            selected = [g for (v, _), g in groups[sweep].items() if v == value]
            means = {m: mean_cost(selected, m) for m in configs[sweep]['methods']}
            reduction = 100 * (1 - means['TRACE'] / means['PCL'])
            reductions[sweep].append(reduction)
            method_order = ('PCL', 'PCD', 'PCG', 'V2VDisCS', 'OPTIMAL', 'OPTIMAL_DISTANCE', 'TRACE')
            lines.append(f'{value:5d}' + ''.join(f'{means[m]:10.2f}' for m in method_order) + f'{reduction:12.2f}')
            benefit_lines.append(f'{value:5d}' + ''.join(
                f'{benefit(selected, baseline)[1]:11.2f}' for baseline in baseline_order))
            paired_lines.append(f'{value:5d}' + ''.join(
                f'{benefit(selected, baseline)[0]:11.2f}' for baseline in baseline_order))
            markdown.append(f'| {value} | ' + ' | '.join(f'{means[m]:.3f}' for m in method_order) + ' |')
        analysis += '\n'.join(lines + benefit_lines + paired_lines) + '\n'
        analysis += ('\nD. AVERAGE BENEFIT OVER THIS SWEEP ONLY\n'
                     'Baseline    Mean scenario improvement    Pooled-total improvement    Mean saving/scenario (min)\n')
        sweep_benefits[sweep] = {}
        for baseline in baseline_order:
            paired, pooled = benefit(sweep_groups, baseline)
            sweep_benefits[sweep][baseline] = paired
            saving = mean_cost(sweep_groups, baseline) - mean_cost(sweep_groups, 'TRACE')
            analysis += f'{baseline:<10}{paired:>24.2f}%{pooled:>27.2f}%{saving:>29.2f}\n'
        counts = {'improved': 0, 'tied': 0, 'worsened': 0}
        for group in sweep_groups:
            difference = cost(group, 'TRACE') - cost(group, 'PCL')
            counts['improved' if difference < -1e-8 else 'worsened' if difference > 1e-8 else 'tied'] += 1
        analysis += (f"TRACE versus PCL in this sweep: {counts['improved']} improved, "
                     f"{counts['tied']} tied, {counts['worsened']} worsened.\n")
        tables[sweep] = '\n'.join(markdown)

    analysis += (f'\nCOMBINED SUMMARY: ALL {len(all_groups)} SCENARIOS\n'
                 + '=' * 60 + '\n'
                 + 'The primary combined average gives every scenario equal weight.\n'
                 + 'Equal-size sweeps consequently receive equal weight.\n'
                 + f'There are {len(all_groups)} sweep/run records but {len(signatures)} unique input instances.\n'
                 + 'A repeated anchor configuration counts once per sweep in this summary;\n'
                 + 'these are not all independent additional input instances.\n\n'
                 + 'Baseline       EV sweep (%)   q sweep (%)'
                 + ('   q+EV sweep (%)' if 'q_occupancy' in sweeps else '')
                 + '   Combined mean (%)   Combined pooled (%)\n')
    for baseline in baseline_order:
        paired, pooled = benefit(all_groups, baseline)
        improvements[baseline] = paired
        weighted = sum(len(groups[s]) * sweep_benefits[s][baseline] for s in sweeps) / len(all_groups)
        assert math.isclose(paired, weighted, abs_tol=1e-10)
        analysis += (f'{baseline:<12}' + ''.join(f'{sweep_benefits[s][baseline]:15.2f}' for s in sweeps)
                     + f'{paired:20.2f}{pooled:22.2f}\n')
    if 'q_occupancy' in sweeps:
        original = list(groups['EV'].values()) + list(groups['q'].values())
        analysis += f'\nREFERENCE: ORIGINAL TWO-SWEEP SUMMARY ({len(original)} records; excludes the new sweep)\n'
        analysis += 'Baseline      Combined mean (%)    Combined pooled (%)\n'
        for baseline in baseline_order:
            paired, pooled = benefit(original, baseline)
            analysis += f'{baseline:<12}{paired:18.2f}{pooled:23.2f}\n'
    overall = mean(improvements.values())
    analysis += (f'\nOptional single headline across all four baseline comparisons: {overall:.2f}%.\n'
                 + f'This averages {len(all_groups)} x {len(baseline_order)} paired percentage reductions,\n'
                 + 'weighting each scenario and baseline equally. It is not the percentage\n'
                 + 'reduction of pooled costs or a comparison to a hypothetical average baseline.\n'
                 + 'For a paper, report the baseline-specific combined values alongside it.\n'
                 + 'OPTIMAL and OPTIMAL_DISTANCE are lower bounds, not competitors over which\n'
                 + 'TRACE claims a positive benefit; their costs are listed in each sweep table.\n')

    analysis += f'''
TRACE versus completed PCL across {len(all_groups)} scenarios:
    Improved: {outcomes['improved']}; tied: {outcomes['tied']}; worsened: {outcomes['worsened']}.
This is an observation, not a global-optimality or improvement guarantee.

EV-COUNT DIAGNOSTICS (MEANS OVER RUNS)

EVs  Occupancy  Changed slots  PCL fallback  PCL start  TRACE start  TRACE travel  TRACE wait  OPT start  Saving/EV
           (%)            (%)         EVs              (all times in minutes per EV)
'''
    for n in evcfg['values']:
        selected = [g for (v, _), g in groups['EV'].items() if v == n]
        avg = lambda method, field: mean(float(g[method][field]) for g in selected)
        occupancy = 100 * n / (evcfg['stations'] * evcfg['q'])
        moved = 100 * avg('TRACE', 'reassigned_evs') / n
        saving = (mean_cost(selected, 'PCL') - mean_cost(selected, 'TRACE')) / n
        analysis += (f"{n:3d}{occupancy:11.1f}{moved:15.1f}{avg('PCL','fallback_assigned_evs'):14.1f}"
                     f"{avg('PCL','mean_start_minutes'):11.2f}{avg('TRACE','mean_start_minutes'):13.2f}"
                     f"{avg('TRACE','mean_travel_minutes'):14.2f}{avg('TRACE','mean_wait_after_arrival_minutes'):12.2f}"
                     f"{avg('OPTIMAL','mean_start_minutes'):11.2f}{saving:11.2f}\n")
    monotone = all(a >= b for a, b in zip(reductions['EV'], reductions['EV'][1:]))
    analysis += f'''
INTERPRETING THE CURRENT EV-COUNT TREND

The mean-total reduction versus PCL is {reductions['EV'][0]:.2f}% at the first
EV-count setting and {reductions['EV'][-1]:.2f}% at the last. Monotonically
nonincreasing across these saved settings: {'yes' if monotone else 'no'}.
The earlier decreasing-trend explanation must not be treated as an unchanged
conclusion after changing the availability distribution; use this new table.

With point count and quota fixed, increasing EV count raises slot occupancy and
competition. More PCL fallback EVs can begin at nearby points and have fewer
preferred-point alternatives under TRACE's initial-point cutoff. These remain
plausible mechanisms, not isolated causal findings. Occupied slots can still be
traded; fallback does not imply an EV cannot improve.

With availability capped at {cap:g}, any trip lasting at least {cap:g} minutes
has zero waiting after arrival under this static model. Travel therefore plays
a larger role than under the former scenario-maximum-based availability rule.
Use the measured travel/wait columns above to quantify that contribution rather
than reusing the former 46.65-minute per-EV estimate.

The availability distribution's upper bound is now fixed across EV-count
settings. EV/point samples, charging profiles, and initial allocations can still
change. A causal follow-up should fix point locations/rates, use a nested EV
sample, and freeze the slot availability vector while varying occupancy.
Runtime depends on hardware/load and is separate from simulated time costs.

REPRODUCIBILITY

{len(all_groups)} scenarios and {len(all_rows)} method-result rows. Configuration JSONs
and instance snapshots in {folder.name}/ are authoritative.
See regenerate_results_and_plots.txt for commands and
experiment_configuration_latex.txt for paper-ready tables.
'''
    (destination / 'analysis_and_average_improvements.txt').write_text(analysis)

    relative_folder = f'results/{folder.name}'
    commands = {}
    for sweep, cfg in configs.items():
        values = ' '.join(map(str, cfg['values']))
        fixed = (f"--q {cfg['q']}" if sweep == 'EV' else f"--ev {cfg['ev']}" if sweep == 'q'
                 else f"--occupancy {cfg['occupancy']}")
        commands[sweep] = (f"python src_TRACE/run_varying_{sweep}.py --values {values} --stations {cfg['stations']} "
                           f"{fixed} --runs {cfg['runs']} --seed {cfg['seed']} --init {cfg['init']} "
                           f"--base-file {cfg['base_file']} --time-scale {cfg['time_scale']:g} "
                           f"--distance-scale {cfg['distance_scale']:g} --max-wait-minutes {cap:g} "
                           f"--output-dir {relative_folder}")
    plot_commands = '\n'.join(f'    python tools/plot_TRACE.py {relative_folder} --sweep {s}' for s in sweeps)
    run_commands = '\n    \n'.join(f'    {commands[s]}' for s in sweeps)
    reproduction = f'''REGENERATE CURRENT TRACE RESULTS, PLOTS, AND REPORTS
==================================================

Run from the TRACE folder in WSL:
    cd TRACE

Current setting: slot availability is uniform [1, {cap:g}] minutes, independent
of maximum travel time. All objective costs use max(travel, availability).
The max-wait-minutes option accepts only values from 1 to 15. The recorded
experiments use {cap:g}; original high-availability results were replaced.

1. REPLOT SAVED RESULTS WITHOUT RERUNNING EXPERIMENTS

{plot_commands}

These read saved summary CSVs and reproduce the curves and standard-error bars,
including saved timing curves. PDF timestamps/metadata may differ.
PDF plots embed TrueType fonts (pdf.fonttype=42) to avoid Type 3 fonts.
Legends use PCL, PCD, PCG, V2VDisCS; nearest-slot completion remains part of each baseline.

2. RERUN THE SAME EXPERIMENT CONFIGURATIONS

{run_commands}

These replace current matching CSVs, JSONs, snapshots and PDFs. Use a different
output directory if preserving an existing bundle is needed. Add --no-plots for
numerical outputs only, then run the plot commands on that output directory.
The sampled points, EVs, charging inputs and baselines are seed-reproducible;
full-rerun timings depend on hardware and load. For identical timing curves,
replot the saved summaries instead. Use controlled load for publication timings.

3. UPDATE THE ANALYSIS AND PAPER CONFIGURATION TABLES

    python tools/write_result_notes.py {relative_folder}

This derives separate benefits for every sweep plus the combined summary
from saved rows. It writes a separate LaTeX configuration for each sweep and shared
charging settings, refreshes the bundle README, and writes the four .txt
files in the parent results folder. Run it after all sweeps finish. No old
numerical estimates are copied into the current analysis.

4. DEPENDENCIES AND VALIDATION

    python -m pip install -r requirements.txt
    python -m unittest discover -s tests -v

Observed environment: Python {platform.python_version()}, NetworkX
{importlib.metadata.version('networkx')}, Matplotlib {importlib.metadata.version('matplotlib')}.
These are observed versions, not a lockfile. Project requirements may install
newer versions. Plot-only reproduction requires the saved summaries and
Matplotlib, not NetworkX. Appearance can vary with library/font versions.

5. OUTPUTS AND SEEDS

{len(sweeps)} row CSVs, {len(sweeps)} summary CSVs, {len(sweeps)} config JSONs, {len(all_groups)} instance snapshots,
and {plot_count} PDFs (four EV-count plots and three per quota-style sweep) are stored in {relative_folder}/.
Primary cost plots use total_start_minutes_varying_<sweep>.pdf;
mean_start_minutes_varying_<sweep>.pdf shows per-EV means, especially useful
when EV count also grows in q_occupancy. Both axes identify q and EV count
in fixed-occupancy plots.
Other plots show the unrestricted optimality gap for every sweep, plus runtime
for the EV-count sweep. Displayed TRACE runtime excludes PCL initialization;
the axis label is simply Runtime (ms). Pipeline timings are retained only in CSVs. Raw/fallback assignment
counts and the distance-restricted optimality gap remain in CSVs, not plots. Error bars are one standard
error over runs. Runtime plots use runtime_ms, not pipeline_runtime_ms.

Each value uses {evcfg['runs']} seeds starting from {evcfg['seed']}.
Availability uses seed+1,000,000; provisional random initialization seed+2,000,000;
original charging inputs seed+3,000,000; V2VDisCS tariff/network inputs
seed+4,000,000 and per-EV criterion weights seed+5,000,000. Completed PCL replaces provisional
ownership. For q_occupancy, N=occupancy*stations*q is exact, with no integer rounding.
Its initial anchor can repeat the fixed-EV quota sweep; combined averages count
records once per sweep and report the unique-input count separately.
Sweep commands and baseline conventions are described in the main README.md. Snapshot JSONs contain charging inputs,
raw/fallback matches, sampled availability, V2VDisCS inputs, and all final assignments.
'''
    (destination / 'regenerate_results_and_plots.txt').write_text(reproduction)

    latex = '% Separate table for each sweep, followed by shared charging inputs.\n'
    latex += '% Standard LaTeX; for a single-column paper replace table* with table.\n'
    latex += '% Integer ranges are inclusive; the fast-point fraction is a probability.\n\n'
    method_names = ', '.join(evcfg['methods']).replace('_', r'\_')
    for sweep, cfg in configs.items():
        values = ','.join(map(str, cfg['values']))
        scenario_count = len(groups[sweep])
        scenario_rows = [
            ('Dataset', r'\texttt{' + cfg['base_file'].replace('_', r'\_') + '}; real distance/time matrices; depot excluded.'),
            ('Charging points', rf"{cfg['stations']} sampled type-\texttt{{f}} points per scenario."),
        ]
        if sweep == 'EV':
            caption = 'Configuration for experiments varying the number of EVs.'
            label = 'tab:trace-varying-ev-config'
            occupancies = ', '.join(f"{100*n/(cfg['stations']*cfg['q']):.2f}\\%" for n in cfg['values'])
            scenario_rows += [
                ('Varied EV count', f"$N\\in\\{{{values}\\}}$."),
                ('Fixed slots per point', f"$q={cfg['q']}$; {cfg['stations']*cfg['q']} total physical slots."),
                ('Slot occupancy', occupancies + ' for the corresponding EV counts.'),
            ]
        elif sweep == 'q':
            caption = 'Configuration for experiments varying charging-slot quota.'
            label = 'tab:trace-varying-q-config'
            capacities = ','.join(str(cfg['stations']*q) for q in cfg['values'])
            occupancies = ', '.join(f"{100*cfg['ev']/(cfg['stations']*q):.2f}\\%" for q in cfg['values'])
            scenario_rows += [
                ('Fixed EV count', f"$N={cfg['ev']}$ per scenario."),
                ('Varied slots per point', f"$q\\in\\{{{values}\\}}$; total physical slots $\\{{{capacities}\\}}$."),
                ('Slot occupancy', occupancies + ' for the corresponding quota values.'),
            ]
        else:
            caption = 'Configuration for jointly increasing quota and EV count at fixed occupancy.'
            label = 'tab:trace-fixed-occupancy-config'
            ev_counts = ','.join(str(setting['ev_count']) for setting in cfg['settings'])
            capacities = ','.join(str(setting['total_slots']) for setting in cfg['settings'])
            occupancy = cfg['settings'][0]['occupancy']
            scenario_rows += [
                ('Varied slots per point', f"$q\\in\\{{{values}\\}}$."),
                ('Corresponding EV counts', f"$N\\in\\{{{ev_counts}\\}}$; total slots $\\{{{capacities}\\}}$."),
                ('Fixed occupancy', rf"$\rho={cfg['occupancy']}$ ({100*occupancy:.2f}\%); $N=\rho Mq$, $M={cfg['stations']}$; exact integer counts, no rounding."),
            ]
        scenario_rows += [
            ('Repetitions and seeds', f"{cfg['runs']} runs per value; seeds {cfg['seed']}--{cfg['seed']+cfg['runs']-1}."),
            ('Size of this sweep', f"{len(cfg['values'])} settings; {scenario_count} scenarios; {len(cfg['methods'])} methods; {len(rows[sweep])} allocation evaluations."),
            ('Compared methods', method_names + '.'),
            ('Evaluation objective', r'$\min\sum_i\max\{t^d_{i,j(i)},t^w_{j(i),k(i)}\}$; all EVs included.'),
            ('Slot availability', rf'$t^w_{{j,k}}\sim\mathcal{{U}}[1,{cfg["max_wait_minutes"]:g}]$ min from scenario time zero; fixed across methods and rounds.'),
            ('TRACE initial allocation', r'Completed PCL physical-slot assignment; all EVs participate; acceptable point list ends at initial point.'),
            ('Preferences and completion', r'Distance-only preferences for TRACE/coalition methods; raw matches preserved; unmatched EVs receive nearest free slots in EV-ID order. V2VDisCS retains its score ordering.'),
            ('Input units and scaling', f"Distance km; travel minutes; distance/time multipliers {cfg['distance_scale']:g}/{cfg['time_scale']:g}."),
            ('Aggregation and runtime', r'Mean over runs; $\pm1$ standard-error bars. Runtime in ms; TRACE excludes PCL initialization.'),
        ]
        latex += _table(caption, label, scenario_rows) + '\n'
    latex += '\n' + _table('Original-baseline charging parameters and reproducibility streams.',
                            'tab:trace-charging-config', [
        ('EV battery and target', r'60 kWh capacity; target fraction 0.8 (48 kWh).'),
        ('EV acceptance rate', r'2 kWh/min (120 kW).'),
        ('Residual battery', r'Uniform integer $\{10,11,\ldots,37\}$ kWh.'),
        ('Fast quota', r'Uniform integer $\{0,1,\ldots,60\}$ kWh.'),
        ('Travel efficiency', r'Uniform choice $\{3,4,5\}$ km/kWh.'),
        ('SLA parameter', r'Uniform choice $\{10,15\}$ min; distinct from the slot-availability cap.'),
        ('Point charging rate', r'2 kWh/min (120 kW) with probability $1/3$; otherwise 1 kWh/min (60 kW).'),
        ('Original point free time', r'$t_{\mathrm{free},j}=0$ min; distinct from sampled physical-slot availability.'),
        ('Coalition energy/duration', r'For PCL/PCD/PCG: target minus residual after travel; energy rounded to 0.1 kWh; charging duration rounded up to integer minutes.'),
        ('Coalition eligibility', r'For PCL/PCD/PCG: battery, fast-quota, and effective-deadline checks; arrival floored only in original SLA calculation.'),
        ('Shared inputs', r'All methods share spatial/time data and availability; original baselines share charging inputs.'),
        ('Seed streams', r'Scenario $s$; availability $s+1{,}000{,}000$; provisional ownership $s+2{,}000{,}000$; charging $s+3{,}000{,}000$.'),
        ('V2VDisCS random weights', r'Five independent uniform $[0,1)$ draws per EV, normalized to sum 1; seed $s+5{,}000{,}000$.'),
        ('V2VDisCS unit tariffs', r'In-network/partner with equal probability; regular ranges $[0.2,0.25]$/$[0.3,0.45]$, fast ranges $[0.4,0.5]$/$[0.5,0.7]$ per kWh; seed $s+4{,}000{,}000$.'),
        ('V2VDisCS score', r'Original normalized tariff, reliability (1), positive charging-rate, floored travel, and charge-available (1) terms; lower is better.'),
        ('V2VDisCS admission', r'Residual battery and free quota only; no fast-quota or cumulative SLA admission filter. Energy is unrounded, as in the source.'),
        ('Baseline slot mapping', r'Selector/admission order to slot-index order; PCL uses EV-ID order. No start-time optimization.'),
        ('PCD port', r'Original ordered energy objective; corrected quota and skip-state handling.'),
    ])
    if '\t' in latex:
        raise ValueError('Unexpected tab escape in generated LaTeX')
    (destination / 'experiment_configuration_latex.txt').write_text(latex)

    summary_headers = {'EV': r'EV sweep (\%)', 'q': r'$q$ sweep (\%)',
                       'q_occupancy': r'$q$+EV sweep (\%)'}
    summary_latex = '\n'.join([
        r'\begin{table*}[t]', r'\centering',
        r'\caption{Average percentage reduction in total charging-start time achieved by TRACE. '
        r'The $q$+EV sweep maintains fixed occupancy. The combined mean weights all sweep/run records equally.}',
        r'\label{tab:trace-improvement}',
        r'\begin{tabular}{l' + 'r' * (len(sweeps) + 1) + '}', r'\hline',
        'Baseline & ' + ' & '.join(summary_headers[s] for s in sweeps) + r' & Combined mean (\%) \\',
        r'\hline',
        *[baseline + ' & ' + ' & '.join(f'{sweep_benefits[s][baseline]:.2f}' for s in sweeps)
          + f' & {improvements[baseline]:.2f}' + r' \\' for baseline in baseline_order],
        r'\hline', r'\end{tabular}', r'\end{table*}', ''])
    (destination / 'result_summary_latex.txt').write_text(summary_latex)

    extra_readme = ''
    if 'q_occupancy' in tables:
        extra_readme = ('\nMean total cost (minutes), quota and EV count increasing at fixed occupancy:\n\n'
                        + tables['q_occupancy'] + '\n\n'
                        + 'The fixed-occupancy mean-time plot is the comparison per EV; total cost\n'
                        + 'also reflects the increasing number of EVs. The shared initial anchor\n'
                        + 'repeats some inputs from the fixed-EV quota sweep.\n')
    readme = f'''# Current capped-availability TRACE results

Slot availability is uniform **1--{cap:g} minutes**, independent of maximum travel
time. The objective remains the sum of `max(travel, availability)` over all EVs.
Original-objective PCL/PCD/PCG and score-based V2VDisCS retain raw matches and
use nearest-slot completion; completed PCL initializes TRACE. Legends use the
method names without a fallback suffix.

This bundle replaces earlier uncapped results. It contains {len(all_groups)}
sweep/run records ({len(signatures)} unique input instances), {len(all_rows)} method rows,
{plot_count} plots, configurations, and input snapshots.

TRACE versus completed PCL: {outcomes['improved']} improved, {outcomes['tied']} tied,
{outcomes['worsened']} worsened. These are observed outcomes, not guarantees.
Average per-scenario reductions: PCL {improvements['PCL']:.2f}%,
PCG {improvements['PCG']:.2f}%, PCD {improvements['PCD']:.2f}%,
V2VDisCS {improvements['V2VDisCS']:.2f}%.

Mean total cost (minutes), EV-count sweep:

{tables['EV']}

Mean total cost (minutes), slot-quota sweep:

{tables['q']}
{extra_readme}

See [current analysis](../analysis_and_average_improvements.txt),
[reproduction commands](../regenerate_results_and_plots.txt), and
[LaTeX configuration tables](../experiment_configuration_latex.txt).

Primary plots: [EV count](total_start_minutes_varying_EV.pdf) and
[slot quota](total_start_minutes_varying_q.pdf). Each point averages scenario
totals over runs, with one-standard-error bars. Mean-time plots instead show
per-EV averages. Runtime depends on hardware/load; plot saved summaries to
retain recorded runtime curves. The original EV and fixed-EV quota sweeps ran concurrently; the
fixed-occupancy sweep was run separately. Use controlled load for timing comparisons.
'''
    (folder / 'README.md').write_text(readme)
    print(f'Updated four text reports and bundle README from {len(all_rows)} result rows.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    write_notes(args.output)
