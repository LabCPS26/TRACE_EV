"""Original energy/SLA policy objectives and authorized nearest-slot fallback."""
from copy import deepcopy
from fractions import Fraction
import itertools
import random
import unittest

from src_TRACE.baselines import minimum_cost
from src_TRACE.evaluate import evaluate
from src_TRACE.initialize import generate_scenario
from src_TRACE.model import Allocation, Scenario
from src_TRACE.preferred_coalition import (
    _candidate, complete_nearest, compute_utility, pcl, pcd, pcg,
    pcl_coalition, pcd_coalition, pcg_coalition)
from src_TRACE.trace import trace


class CoalitionTests(unittest.TestCase):
    def test_original_pcl_utility_feasible_and_infeasible(self):
        self.assertEqual(compute_utility([]), 0)
        feasible = [(0, 2, 6, 5), (1, 1, 3, 5)]
        self.assertAlmostEqual(compute_utility(feasible), 6/5 + 3/5)
        infeasible = [(0, 6, 12, 8), (1, 5, 9, 8)]
        self.assertAlmostEqual(compute_utility(infeasible), -8/12 - 8/9)

    def test_original_pcl_removal_and_original_pcg_deadlines(self):
        rows = [(0, 6, 12, 8), (1, 5, 9, 8)]
        self.assertEqual(pcl_coalition(rows, 2), [rows[1]])
        self.assertEqual(pcg_coalition(rows, 2), [rows[0]])
        self.assertEqual(pcd_coalition(rows, 2), [rows[0]])
        # Selection can reject all EVs; it must not force maximum cardinality.
        impossible = [(0, 10, 5, 2)]
        for selector in (pcl_coalition, pcd_coalition, pcg_coalition):
            self.assertEqual(selector(impossible, 1), [])
            self.assertEqual(selector([], 1), [])
            self.assertEqual(selector(rows, 0), [])

    def test_pcl_single_member_replacement_uses_original_utility(self):
        rows = [(0, 9, 20, 10), (1, 3, 18, 10), (2, 2, 10, 10)]
        selected = pcl_coalition(rows, 2)
        self.assertEqual({row[0] for row in selected}, {1, 2})
        self.assertAlmostEqual(compute_utility(selected), 2.8)

    def test_pcd_energy_dp_against_bruteforce_in_original_order(self):
        for seed in range(70):
            rng = random.Random(seed)
            rows = [(ev, rng.randrange(1, 7), rng.randrange(1, 100)/10, rng.randrange(1, 16))
                    for ev in range(7)]
            ordered = sorted(rows, key=lambda row: (-row[2]/row[3], row[0]))
            q = seed % 4
            feasible = []
            for k in range(q + 1):
                for selected in itertools.combinations(ordered, k):
                    elapsed, valid = 0, True
                    for row in selected:
                        elapsed += row[1]
                        valid &= elapsed <= row[3]
                    if valid:
                        feasible.append(sum((Fraction(str(row[2])) for row in selected), Fraction(0)))
            result = pcd_coalition(rows, q)
            actual = sum((Fraction(str(row[2])) for row in result), Fraction(0))
            self.assertEqual(actual, max(feasible))
            self.assertLessEqual(len(result), q)
            self.assertEqual(len({row[0] for row in result}), len(result))
            elapsed = 0
            for row in result:
                elapsed += row[1]
                self.assertLessEqual(elapsed, row[3])

    def test_candidate_energy_duration_and_effective_deadline(self):
        s = Scenario({0: {0: 12}}, {0: {0: 5.9}}, {(0, 0): 100}, {0: (0, 0)})
        parameters = dict(evs={0: dict(rate_kwh_per_minute=2, battery_kwh=60,
            target_fraction=.8, fast_quota_kwh=60, sla_minutes=10, residual_kwh=20,
            km_per_kwh=4)}, points={0: dict(rate_kwh_per_minute=1, free_minutes=8)})
        # residual after travel=17; energy=31; charging=31; effective deadline=38.
        self.assertEqual(_candidate(s, parameters, 0, 0), (0, 31, 31, 38))
        parameters['points'][0]['rate_kwh_per_minute'] = 2
        self.assertEqual(_candidate(s, parameters, 0, 0), (0, 16, 31, 23))
        parameters['evs'][0]['fast_quota_kwh'] = 31
        self.assertIsNone(_candidate(s, parameters, 0, 0))
        parameters['points'][0]['rate_kwh_per_minute'] = 1
        parameters['evs'][0]['residual_kwh'] = 2
        self.assertIsNone(_candidate(s, parameters, 0, 0))

    def test_nearest_completion_preserves_raw_slots_and_ignores_wait(self):
        s = Scenario({0: {0: 10, 1: 1}, 1: {0: 1, 1: 5}, 2: {0: 1, 1: 5}},
                     {0: {0: 10, 1: 1}, 1: {0: 1, 1: 5}, 2: {0: 1, 1: 5}},
                     {(0, 0): 1000, (0, 1): 1000, (1, 0): 0},
                     {0: (0, 0), 1: (0, 1), 2: (1, 0)})
        raw = {0: (0, 0)}
        final, fallback = complete_nearest(s, raw)
        self.assertEqual(final, {0: (0, 0), 1: (0, 1), 2: (1, 0)})
        self.assertEqual(fallback, {1: (0, 1), 2: (1, 0)})
        self.assertEqual(raw, {0: (0, 0)})
        s.validate_allocation(Allocation(final))
        with self.assertRaises(ValueError):
            complete_nearest(s, {0: (0, 0), 1: (0, 0)})

    def test_raw_and_completed_allocations_ignore_slot_availability(self):
        s = generate_scenario(15, 4, 4, seed=9, synthetic=True)
        other = deepcopy(s)
        other.availability = {slot: 1000000 - value for slot, value in s.availability.items()}
        for algorithm in (pcl, pcd, pcg):
            first, second = algorithm(s), algorithm(other)
            self.assertEqual(first, second)
            self.assertNotEqual(evaluate(s, first)['total_start_minutes'],
                                evaluate(other, second)['total_start_minutes'])

    def test_unreachable_ev_is_kept_unassigned_raw_and_completed_nearest(self):
        s = generate_scenario(3, 2, 2, seed=3, synthetic=True)
        s.charging['evs'][0]['residual_kwh'] = .000001
        for algorithm in (pcl, pcd, pcg):
            result = algorithm(s)
            self.assertNotIn(0, result.details['raw_slots'])
            self.assertIn(0, result.details['fallback_slots'])
            self.assertEqual(result.slots[0], result.details['fallback_slots'][0])
            s.validate_allocation(result)

    def test_initial_ownership_is_not_used_by_any_coalition_method(self):
        s = generate_scenario(6, 3, 3, seed=4, synthetic=True)
        reversed_initial = dict(zip(sorted(s.initial), reversed(list(s.initial.values()))))
        alternate = s.with_initial(Allocation(reversed_initial), 'alternate')
        for algorithm in (pcl, pcd, pcg):
            self.assertEqual(algorithm(s).slots, algorithm(alternate).slots)

    def test_completed_pcl_initialization_does_not_mutate_scenario(self):
        s = generate_scenario(8, 3, 3, seed=6, synthetic=True)
        original = deepcopy(s)
        allocation = pcl(s)
        initialized = s.with_initial(allocation, 'PCL_NEAREST_COMPLETION')
        self.assertEqual(s, original)
        self.assertEqual(initialized.initial, allocation.slots)
        self.assertIs(initialized.availability, s.availability)
        self.assertIs(initialized.charging, s.charging)
        self.assertIsNot(initialized.initial, allocation.slots)
        self.assertEqual(evaluate(initialized, allocation)['reassigned_evs'], 0)
        initialized.validate_allocation(trace(initialized), True)

    def test_randomized_completion_preserves_raw_assignments_and_lower_bounds(self):
        for n in (5, 6):
            for seed in range(25):
                s = generate_scenario(n, 3, 2, seed=seed, synthetic=True)
                original = deepcopy(s)
                for algorithm in (pcl, pcd, pcg):
                    result = algorithm(s)
                    s.validate_allocation(result)
                    self.assertEqual(result, algorithm(s))
                    self.assertEqual(s, original)
                    self.assertLessEqual(result.stats['proposals'], n * 3)
                    self.assertEqual(result.stats['raw_assigned_evs'] + result.stats['fallback_assigned_evs'], n)
                    self.assertEqual(result.stats['raw_unassigned_evs'], result.stats['fallback_assigned_evs'])
                    self.assertFalse(set(result.details['raw_slots']) & set(result.details['fallback_slots']))
                    for ev, slot in result.details['raw_slots'].items():
                        self.assertEqual(result.slots[ev], slot)
                initialized = s.with_initial(pcl(s), 'PCL_NEAREST_COMPLETION')
                result = trace(initialized)
                initialized.validate_allocation(result, True)
                optimum = evaluate(initialized, minimum_cost(initialized, True))['total_start_minutes']
                self.assertGreaterEqual(evaluate(initialized, result)['total_start_minutes'] + 1e-8, optimum)


if __name__ == '__main__':
    unittest.main()
