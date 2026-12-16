"""Correctness checks for TRACE, its model, and exact assignment baselines."""
from copy import deepcopy
import csv
from fractions import Fraction
import itertools
import json
import random
import tempfile
from pathlib import Path
import unittest

import networkx as nx

from src_TRACE.baselines import distance_greedy, minimum_cost
from src_TRACE.evaluate import evaluate
from src_TRACE.hungarian import solve_minimum_cost
from src_TRACE.initialize import generate_scenario
from src_TRACE.model import Allocation, Scenario
from src_TRACE.runner_common import run_experiment
from src_TRACE.preferred_coalition import pcl
from src_TRACE.trace import build_valid_graph, construct_edges, find_valid_cycles, trace


def make_scenario(distances, times, availability, initial):
    return Scenario(distances, times, availability, initial)


class TraceTests(unittest.TestCase):
    def test_real_cycle_swaps_slots(self):
        s = make_scenario({0: {0: 9, 1: 1}, 1: {0: 1, 1: 9}},
                          {0: {0: 9, 1: 1}, 1: {0: 1, 1: 9}},
                          {(0, 0): 1, (1, 0): 1}, {0: (0, 0), 1: (1, 0)})
        result = trace(s)
        self.assertEqual(result.slots, {0: (1, 0), 1: (0, 0)})
        self.assertEqual(result.stats['real_cycles'], 1)
        self.assertEqual(result.stats['virtual_cycles'], 0)

    def test_virtual_cycle_closes_path_and_leaves_source_vacant(self):
        s = make_scenario({0: {0: 10, 1: 1, 2: 15}},
                          {0: {0: 10, 1: 1, 2: 15}},
                          {(0, 0): 2, (1, 0): 2, (2, 0): 1}, {0: (0, 0)})
        result = trace(s)
        self.assertEqual(result.slots, {0: (1, 0)})
        self.assertEqual(result.stats['virtual_cycles'], 1)
        self.assertNotIn((0, 0), result.slots.values())
        self.assertEqual(evaluate(s, result)['empty_slots'], 2)

    def test_initial_point_is_processed_with_minimum_slot_cost(self):
        s = make_scenario({0: {0: 1}}, {0: {0: 2}},
                          {(0, 0): 20, (0, 1): 3}, {0: (0, 0)})
        self.assertEqual(trace(s).slots[0], (0, 1))

    def test_maximum_not_sum_and_deterministic_tie_breaking(self):
        s = make_scenario({0: {0: 1}}, {0: {0: 10}},
                          {(0, 0): 9, (0, 1): 1}, {0: (0, 0)})
        # Both slots cost max(10, availability)=10; lowest ID wins.
        self.assertEqual(trace(s).slots[0], (0, 0))
        self.assertEqual(s.cost(0, (0, 0)), 10)

    def test_preferences_ignore_waiting_and_travel_time(self):
        s = make_scenario({0: {0: 2, 1: 1}}, {0: {0: 1, 1: 50}},
                          {(0, 0): 1, (1, 0): 100}, {0: (0, 0)})
        self.assertEqual(s.preferences[0], [1, 0])
        result = trace(s)
        self.assertEqual(result.slots[0], (1, 0))
        metrics = evaluate(s, result)
        self.assertEqual(metrics['cost_worsened_evs'], 1)
        self.assertEqual(metrics['distance_restriction_violations'], 0)
        self.assertEqual(metrics['mean_wait_after_arrival_minutes'], 50)
        self.assertEqual(metrics['mean_start_minutes'], 100)

    def test_does_not_consider_points_below_initial_point(self):
        s = make_scenario({0: {0: 1, 1: 2}}, {0: {0: 2, 1: 1}},
                          {(0, 0): 100, (1, 0): 1}, {0: (0, 0)})
        self.assertEqual(trace(s).slots[0], (0, 0))
        self.assertEqual(minimum_cost(s).slots[0], (1, 0))
        self.assertEqual(minimum_cost(s, True).slots[0], (0, 0))

    def test_minimum_cost_slot_selected_within_point(self):
        s = make_scenario({0: {0: 2, 1: 1}}, {0: {0: 2, 1: 3}},
                          {(0, 0): 1, (1, 0): 30, (1, 1): 4}, {0: (0, 0)})
        self.assertEqual(trace(s).slots[0], (1, 1))

    def test_valid_degrees_not_candidate_degrees_and_no_virtual_isolated_targets(self):
        graph = nx.DiGraph()
        for slot, owner, weight in (((0, 0), 0, 1), ((1, 0), 1, 1),
                                    ((2, 0), None, 1), ((3, 0), None, 1)):
            graph.add_node(slot, owner=owner, weight=weight)
        graph.add_edge((0, 0), (2, 0), weight=1)
        graph.add_edge((0, 0), (1, 0), weight=20)
        graph.add_edge((1, 0), (2, 0), weight=1)
        graph.add_edge((1, 0), (0, 0), weight=20)
        # All real vertices have incoming candidate edges, but neither has an
        # incoming selected edge. Only virtual slot (2,0) should be connected.
        valid = build_valid_graph(graph)
        self.assertEqual(list(valid.successors((2, 0))), [(0, 0)])
        self.assertEqual(valid.out_degree((3, 0)), 0)
        self.assertFalse(graph.has_edge((2, 0), (0, 0)))
        self.assertEqual(find_valid_cycles(valid), [[(0, 0), (2, 0)]])
        self.assertTrue(all(valid.out_degree(v) <= 1 for v in valid))

    def test_no_zero_indegree_real_target_requires_no_virtual_edge(self):
        graph = nx.DiGraph()
        for slot, owner in (((0, 0), 0), ((1, 0), 1), ((2, 0), None)):
            graph.add_node(slot, owner=owner, weight=1)
        graph.add_edge((0, 0), (1, 0), weight=1)
        graph.add_edge((1, 0), (0, 0), weight=1)
        valid = build_valid_graph(graph)
        self.assertEqual(valid.out_degree((2, 0)), 0)
        self.assertEqual(find_valid_cycles(valid), [[(0, 0), (1, 0)]])

    def test_removed_points_and_slots_are_skipped(self):
        s = make_scenario({0: {0: 3, 1: 1, 2: 2}}, {0: {0: 3, 1: 1, 2: 2}},
                          {(0, 0): 1, (1, 0): 1, (2, 0): 1, (2, 1): 2}, {0: (0, 0)})
        graph = nx.DiGraph()
        graph.add_node((0, 0), owner=0, weight=1)
        graph.add_node((2, 1), owner=None, weight=2)
        prefs = {0: [1, 2, 0]}
        construct_edges(s, graph, prefs)
        self.assertEqual(list(graph.successors((0, 0))), [(2, 1)])
        self.assertEqual(prefs[0], [0])

    def test_round_robin_one_edge_per_involved_virtual(self):
        graph = nx.DiGraph()
        for cp in range(6):
            graph.add_node((cp, 0), owner=cp if cp < 3 else None, weight=1)
        for cp in range(3):
            graph.add_edge((cp, 0), (cp + 3, 0), weight=1)
        valid = build_valid_graph(graph)
        for cp in range(3):
            self.assertEqual(list(valid.successors((cp + 3, 0))), [(cp, 0)])
        self.assertEqual(len(find_valid_cycles(valid)), 3)

    def test_multiple_rounds_and_own_slot_fallback(self):
        # EV 0 keeps its own slot. EV 1's edge to that removed slot
        # disappears; it must proceed to its own point next round.
        s = make_scenario({0: {0: 1, 1: 2, 2: 3}, 1: {0: 1, 1: 2, 2: 3}},
                          {0: {0: 1, 1: 2, 2: 3}, 1: {0: 1, 1: 2, 2: 3}},
                          {(0, 0): 1, (1, 0): 1, (2, 0): 1}, {0: (0, 0), 1: (1, 0)})
        result = trace(s)
        self.assertEqual(result.stats['rounds'], 2)
        self.assertEqual(result.slots, {0: (0, 0), 1: (1, 0)})

    def test_randomized_invariants_lower_bounds_and_no_mutation(self):
        for seed in range(80):
            with self.subTest(seed=seed):
                s = generate_scenario(n_ev=5, stations=3, q=2, seed=seed, synthetic=True)
                original = deepcopy(s)
                result = trace(s)
                s.validate_allocation(result, True)
                self.assertLessEqual(result.stats['rounds'], 5)
                self.assertEqual(result.slots, trace(s).slots)
                self.assertEqual(s, original)
                total = evaluate(s, result)['total_start_minutes']
                restricted = evaluate(s, minimum_cost(s, True))['total_start_minutes']
                unrestricted = evaluate(s, minimum_cost(s))['total_start_minutes']
                self.assertGreaterEqual(total + 1e-8, restricted)
                self.assertGreaterEqual(restricted + 1e-8, unrestricted)
                s.validate_allocation(distance_greedy(s))

    def test_full_capacity_invariants(self):
        for seed in range(20):
            s = generate_scenario(n_ev=6, stations=3, q=2, seed=seed, synthetic=True)
            result = trace(s)
            s.validate_allocation(result, True)
            self.assertEqual(result.stats['virtual_cycles'], 0)

    def test_invalid_initial_allocation_rejected(self):
        with self.assertRaises(ValueError):
            make_scenario({0: {0: 1}, 1: {0: 2}}, {0: {0: 1}, 1: {0: 2}},
                          {(0, 0): 1}, {0: (0, 0), 1: (0, 0)})
        with self.assertRaises(ValueError):
            generate_scenario(4, 1, 2, synthetic=True)
        for upper in (0, 16, float('inf'), float('nan'), True):
            with self.assertRaises(ValueError):
                generate_scenario(2, 1, 2, synthetic=True, max_wait_minutes=upper)

    def test_seed_and_waiting_range_independent_of_global_rng(self):
        s = generate_scenario(5, 3, 2, seed=123, synthetic=True)
        random.seed(900)
        for _ in range(50):
            random.random()
        self.assertEqual(s, generate_scenario(5, 3, 2, seed=123, synthetic=True))
        self.assertNotEqual(s, generate_scenario(5, 3, 2, seed=124, synthetic=True))
        self.assertTrue(all(1 <= t <= 15 for t in s.availability.values()))
        self.assertEqual(s.metadata['availability_max_minutes'], 15)

    def test_availability_cap_is_independent_of_travel_time(self):
        normal = generate_scenario(5, 3, 2, seed=123, synthetic=True)
        short = generate_scenario(5, 3, 2, seed=123, time_scale=1e-9, synthetic=True)
        self.assertEqual(normal.availability, short.availability)
        self.assertLess(short.metadata['max_travel_minutes'], 1)
        lower = generate_scenario(5, 3, 2, seed=123, synthetic=True, max_wait_minutes=5)
        self.assertTrue(all(1 <= value <= 5 for value in lower.availability.values()))
        self.assertEqual(normal.initial, lower.initial)
        self.assertEqual(normal.charging, lower.charging)
        self.assertEqual(normal.distances, lower.distances)

    def test_start_time_is_max_and_after_arrival_wait_is_not_availability(self):
        s = make_scenario({0: {0: 1}, 1: {0: 2}}, {0: {0: 10}, 1: {0: 3}},
                          {(0, 0): 5, (0, 1): 8}, {0: (0, 0), 1: (0, 1)})
        metrics = evaluate(s, Allocation(dict(s.initial)))
        self.assertEqual(s.cost(0, (0, 0)), 10)
        self.assertEqual(s.cost(1, (0, 1)), 8)
        self.assertEqual(metrics['total_start_minutes'], 18)
        self.assertEqual(metrics['mean_wait_after_arrival_minutes'], 2.5)
        self.assertEqual(metrics['mean_start_minutes'],
                         metrics['mean_travel_minutes'] + metrics['mean_wait_after_arrival_minutes'])

    def test_dataset_units_and_only_charging_stations(self):
        s = generate_scenario(4, 3, 2, seed=123)
        data = Path(__file__).resolve().parents[1] / 'data'
        with (data / 'combined_data_jd200_1.csv').open(newline='') as stream:
            types = {int(row['ID']): row['type'] for row in csv.DictReader(stream)}
        self.assertTrue(all(types[cp] == 'f' for cp in s.metadata['cp_global_ids']))
        ev = s.metadata['ev_global_ids'][0]
        cp = s.metadata['cp_global_ids'][0]
        with (data / 'time_matrix_jd200_1.csv').open(newline='') as stream:
            row = next(row for row in csv.DictReader(stream) if int(row['']) == ev)
        self.assertEqual(s.travel_times[0][0], float(row[str(cp)]))
        with (data / 'distance_matrix_jd200_1.csv').open(newline='') as stream:
            row = next(row for row in csv.DictReader(stream) if int(row['']) == ev)
        self.assertEqual(s.distances[0][0], float(row[str(cp)]) / 1000)


class HungarianTests(unittest.TestCase):
    def test_exact_minimum_agrees_with_brute_force(self):
        for seed in range(30):
            rng = random.Random(seed)
            costs = {user: {slot: Fraction(rng.randrange(100), 10)
                            for slot in range(4) if slot == user or rng.random() < .6}
                     for user in range(3)}
            expected = min(sum(costs[user][slot] for user, slot in enumerate(slots))
                           for slots in itertools.permutations(range(4), 3)
                           if all(slot in costs[user] for user, slot in enumerate(slots)))
            result = solve_minimum_cost(costs)
            self.assertEqual(result.objective, expected)
            self.assertEqual(len(set(result.slots.values())), 3)

    def test_infeasibility_and_zero_cost(self):
        with self.assertRaises(ValueError):
            solve_minimum_cost({0: {0: 1}, 1: {0: 1}})
        with self.assertRaises(ValueError):
            solve_minimum_cost({0: {0: 1}, 1: {0: 2}, 2: {1: 1, 2: 2}})
        self.assertEqual(solve_minimum_cost({0: {0: 0, 1: 0}, 1: {0: 0, 1: 0}}).objective, 0)
        self.assertEqual(solve_minimum_cost({}).slots, {})


class ExperimentTests(unittest.TestCase):
    def test_paired_outputs_and_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            args = ['--values', '3', '--runs', '2', '--stations', '2', '--q', '2',
                    '--synthetic', '--no-plots', '--output-dir', folder]
            path = run_experiment('EV', args)
            with path.open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 14)
            self.assertEqual({row['seed'] for row in rows}, {'123', '124'})
            self.assertTrue(all(int(row['assigned_evs']) == 3 for row in rows))
            for row in rows:
                self.assertGreaterEqual(float(row['gap_to_optimal_minutes']), 0)
            saved = json.loads((Path(folder) / 'instances_EV/value_3_seed_123.json').read_text())
            self.assertEqual(saved['initial'], saved['allocations']['PCL'])
            self.assertIn('charging_parameters', saved)
            self.assertIn('v2v_inputs', saved)
            self.assertEqual(saved['metadata']['availability_max_minutes'], 15)
            self.assertTrue(all(1 <= slot['availability_minutes'] <= 15 for slot in saved['slots']))
            self.assertEqual(set(saved['baseline_details']), {'PCL', 'PCD', 'PCG', 'V2VDisCS'})
            for method in ('PCL', 'PCD', 'PCG', 'V2VDisCS'):
                detail = saved['baseline_details'][method]
                self.assertEqual({**detail['raw_slots'], **detail['fallback_slots']},
                                 saved['allocations'][method])
            self.assertEqual(saved['metadata']['initialization'], 'PCL_NEAREST_COMPLETION')
            self.assertEqual(set(saved['allocations']), {'PCL', 'PCD', 'PCG', 'V2VDisCS', 'OPTIMAL', 'OPTIMAL_DISTANCE', 'TRACE'})
            for row in rows:
                if row['method'] == 'PCL':
                    self.assertEqual(int(row['reassigned_evs']), 0)
                    self.assertEqual(float(row['initial_minus_final_minutes']), 0)
                if row['method'] == 'TRACE':
                    self.assertAlmostEqual(float(row['pipeline_runtime_ms']),
                                           float(row['runtime_ms']) + float(row['initialization_ms']))
            s = Scenario(
                {int(ev): {int(cp): d for cp, d in values.items()} for ev, values in saved['distances_km'].items()},
                {int(ev): {int(cp): t for cp, t in values.items()} for ev, values in saved['travel_minutes'].items()},
                {(slot['point'], slot['index']): slot['availability_minutes'] for slot in saved['slots']},
                {int(ev): tuple(slot) for ev, slot in saved['initial'].items()})
            self.assertEqual(trace(s).slots,
                             {int(ev): tuple(slot) for ev, slot in saved['allocations']['TRACE'].items()})
            charging = saved['charging_parameters']
            s.charging = {**charging,
                          'evs': {int(ev): values for ev, values in charging['evs'].items()},
                          'points': {int(cp): values for cp, values in charging['points'].items()}}
            self.assertEqual(pcl(s).slots, s.initial)
            from src_TRACE.v2v_dis import v2v_discs
            inputs = saved['v2v_inputs']
            s.v2v_inputs = {**inputs,
                            'prices': {int(cp): v for cp, v in inputs['prices'].items()},
                            'weights': {int(ev): v for ev, v in inputs['weights'].items()},
                            'networks': {int(cp): v for cp, v in inputs['networks'].items()}}
            self.assertEqual(v2v_discs(s).slots,
                             {int(ev): tuple(slot) for ev, slot in saved['allocations']['V2VDisCS'].items()})
            self.assertTrue((Path(folder) / 'summary_varying_EV.csv').exists())
            before = [{k: v for k, v in row.items() if k not in ('runtime_ms', 'pipeline_runtime_ms', 'initialization_ms')} for row in rows]
            run_experiment('EV', args)
            with path.open(newline='') as stream:
                after = [{k: v for k, v in row.items() if k not in ('runtime_ms', 'pipeline_runtime_ms', 'initialization_ms')} for row in csv.DictReader(stream)]
            self.assertEqual(before, after)

    def test_random_initialization_remains_a_separate_comparison(self):
        with tempfile.TemporaryDirectory() as folder:
            path = run_experiment('EV', ['--values', '3', '--runs', '1', '--stations', '2',
                '--q', '2', '--synthetic', '--init', 'random', '--no-plots', '--output-dir', folder])
            with path.open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 8)
            self.assertEqual({row['method'] for row in rows},
                             {'INITIAL', 'PCL', 'PCD', 'PCG', 'V2VDisCS', 'OPTIMAL', 'OPTIMAL_DISTANCE', 'TRACE'})
            self.assertTrue(all(row['initialization'] == 'random' for row in rows))
            self.assertTrue(all(float(row['initialization_ms']) == 0 for row in rows))
            self.assertTrue(all(row['runtime_ms'] == row['pipeline_runtime_ms'] for row in rows))
            saved = json.loads((Path(folder) / 'instances_EV/value_3_seed_123.json').read_text())
            self.assertEqual(saved['initial'], saved['allocations']['INITIAL'])
            self.assertEqual(saved['metadata']['initialization'], 'random')

    def test_quota_sweep_and_reject_infeasible_capacity(self):
        with tempfile.TemporaryDirectory() as folder:
            path = run_experiment('q', ['--values', '1', '2', '--ev', '2', '--stations', '2',
                '--runs', '1', '--synthetic', '--no-plots', '--output-dir', folder])
            with path.open(newline='') as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 14)
            with self.assertRaises(SystemExit):
                run_experiment('EV', ['--values', '10', '--stations', '1', '--q', '1'])
            with self.assertRaises(SystemExit):
                run_experiment('EV', ['--max-wait-minutes', '16'])


if __name__ == '__main__':
    unittest.main()
