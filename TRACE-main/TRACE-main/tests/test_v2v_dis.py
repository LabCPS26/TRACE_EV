"""Original V2VDisCS scoring/admission, independent seeds, and completion."""
from copy import deepcopy
import math
import random
import unittest

from src_TRACE.initialize import generate_scenario
from src_TRACE.model import Scenario
from src_TRACE.v2v_dis import generate_v2v_inputs, point_scores, v2v_discs


def scenario():
    users = {ev: dict(rate_kwh_per_minute=2, battery_kwh=60, target_fraction=.8,
                     fast_quota_kwh=0, sla_minutes=10, residual_kwh=30, km_per_kwh=4)
             for ev in (0, 1)}
    charging = dict(evs=users, points={0: dict(rate_kwh_per_minute=1, free_minutes=0),
                                     1: dict(rate_kwh_per_minute=2, free_minutes=0)})
    inputs = dict(prices={0: .4, 1: .2}, weights={0: [.2]*5, 1: [.2]*5})
    return Scenario({ev: {0: 1, 1: 10} for ev in users},
                    {ev: {0: 10.9, 1: 20.9} for ev in users},
                    {(0, 0): 14, (1, 0): 1}, {0: (0, 0), 1: (1, 0)},
                    charging=charging, v2v_inputs=inputs)


class V2VTests(unittest.TestCase):
    def test_original_normalized_five_criterion_score(self):
        s = scenario()
        scores = point_scores(s, s.charging, s.v2v_inputs)
        # Global max floor(travel)=20. Constants reliability and charge are 1.
        self.assertAlmostEqual(scores[0][0], .2 * (1 + 1 + .5 + .5 + 1))
        self.assertAlmostEqual(scores[0][1], .2 * (.5 + 1 + 1 + 1 + 1))
        self.assertAlmostEqual(scores[0][0], .8)
        self.assertAlmostEqual(scores[0][1], .9)

    def test_score_not_nearest_point_and_sequential_quota(self):
        s = scenario()
        s.v2v_inputs['weights'] = {ev: [1, 0, 0, 0, 0] for ev in s.initial}
        result = v2v_discs(s)
        # EV 0 chooses the cheaper farther point; EV 1 cannot reuse its slot.
        self.assertEqual(result.details['raw_slots'], {0: (1, 0), 1: (0, 0)})
        self.assertEqual(result.stats['fallback_assigned_evs'], 0)
        s.validate_allocation(result)

    def test_positive_rate_cost_and_no_fast_quota_or_sla_filter(self):
        s = scenario()
        s.v2v_inputs['weights'] = {ev: [0, 0, 1, 0, 0] for ev in s.initial}
        scores = point_scores(s, s.charging, s.v2v_inputs)
        self.assertEqual(scores[0], {0: .5, 1: 1})
        s.v2v_inputs['weights'] = {ev: [1, 0, 0, 0, 0] for ev in s.initial}
        s.charging['points'][1]['free_minutes'] = 1000
        result = v2v_discs(s)
        self.assertEqual(result.details['raw_slots'][0], (1, 0))
        self.assertEqual(s.charging['evs'][0]['fast_quota_kwh'], 0)
        self.assertLess(result.details['raw_coalitions'][1][0][3], 0)

    def test_unreachable_ev_uses_shared_nearest_slot_completion(self):
        s = scenario()
        s.charging['evs'][0]['residual_kwh'] = .00001
        result = v2v_discs(s)
        self.assertNotIn(0, result.details['raw_slots'])
        self.assertIn(0, result.details['fallback_slots'])
        self.assertEqual(result.stats['fallback_assigned_evs'], 1)
        self.assertEqual(result.stats['raw_assigned_evs'], 1)
        for ev, slot in result.details['raw_slots'].items():
            self.assertEqual(result.slots[ev], slot)
        s.validate_allocation(result)

    def test_availability_and_initial_ownership_do_not_affect_assignment(self):
        s = scenario()
        other = deepcopy(s)
        other.availability = {(0, 0): 1, (1, 0): 15}
        other.initial = {0: (1, 0), 1: (0, 0)}
        self.assertEqual(v2v_discs(s), v2v_discs(other))

    def test_all_subminute_travel_has_finite_scores_and_id_ties(self):
        s = scenario()
        s.travel_times = {ev: {0: .1, 1: .9} for ev in s.initial}
        s.v2v_inputs['weights'] = {ev: [0, 0, 0, 1, 0] for ev in s.initial}
        scores = point_scores(s, s.charging, s.v2v_inputs)
        self.assertEqual(scores[0], {0: 0, 1: 0})
        self.assertEqual(v2v_discs(s).slots, {0: (0, 0), 1: (1, 0)})

    def test_seeded_weights_tariff_ranges_and_no_global_rng_mutation(self):
        s = generate_scenario(12, 6, 2, seed=123, synthetic=True)
        state = random.getstate()
        inputs = generate_v2v_inputs(s.initial, s.charging['points'], s.charging, s.seed)
        self.assertEqual(random.getstate(), state)
        self.assertEqual(inputs, s.v2v_inputs)
        self.assertNotEqual(inputs, generate_v2v_inputs(s.initial, s.charging['points'], s.charging, 124))
        for weights in inputs['weights'].values():
            self.assertEqual(len(weights), 5)
            self.assertTrue(all(0 <= w <= 1 for w in weights))
            self.assertAlmostEqual(sum(weights), 1)
        for cp, price in inputs['prices'].items():
            fast = s.charging['points'][cp]['rate_kwh_per_minute'] == 2
            partner = inputs['networks'][cp] == 'partner'
            low, high = ((.5, .7) if partner else (.4, .5)) if fast else ((.3, .45) if partner else (.2, .25))
            self.assertTrue(low <= price <= high)

    def test_reproducibility_no_mutation_and_full_allocation(self):
        for n in (5, 6):
            for seed in range(20):
                s = generate_scenario(n, 3, 2, seed=seed, synthetic=True)
                before = deepcopy(s)
                first = v2v_discs(s)
                self.assertEqual(first, v2v_discs(s))
                self.assertEqual(s, before)
                s.validate_allocation(first)
                self.assertEqual(first.stats['raw_assigned_evs'] + first.stats['fallback_assigned_evs'], n)
                self.assertEqual({**first.details['raw_slots'], **first.details['fallback_slots']}, first.slots)

    def test_invalid_score_inputs_are_rejected(self):
        for bad in ([1, 0], [0, 0, 0, 0, 0], [1, -1, 1, 0, 0], [math.nan]*5):
            s = scenario()
            s.v2v_inputs['weights'][0] = bad
            with self.assertRaises(ValueError):
                v2v_discs(s)


if __name__ == '__main__':
    unittest.main()
