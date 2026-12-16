"""V2VDisCS weighted-score baseline, with seeded random inputs.

The original positive normalized-rate term, constant reliability/charge terms,
and battery-only admission test are preserved. No slot availability is scored.
"""
import math
import random

from .charging import generate_charging_parameters
from .model import Allocation
from .preferred_coalition import complete_nearest

SOURCE = dict(method='V2VDisCS', implementation='anonymous review version')


def generate_v2v_inputs(users, points, charging, seed):
    """Source tariff ranges, conditioned on shared rate and sampled network.

    Separate local streams preserve every pre-existing sampled input. Uniform
    Python random draws replace unseeded NumPy draws with the same weight
    distribution (five independent uniforms normalized per EV), not its bitstream.
    Network membership has equal probability; tariffs use source helper ranges.
    """
    price_rng = random.Random(seed + 4_000_000)
    weight_rng = random.Random(seed + 5_000_000)
    prices, networks = {}, {}
    for cp in sorted(points):
        partner = bool(price_rng.randrange(2))
        fast = charging['points'][cp]['rate_kwh_per_minute'] == 2
        low, high = ((.5, .7) if partner else (.4, .5)) if fast else (
            (.3, .45) if partner else (.2, .25))
        networks[cp] = 'partner' if partner else 'in-network'
        prices[cp] = price_rng.uniform(low, high)
    weights = {}
    for ev in sorted(users):
        values = [weight_rng.random() for _ in range(5)]
        total = sum(values)
        weights[ev] = [value / total for value in values] if total else [.2] * 5
    return dict(price_seed=seed + 4_000_000, weight_seed=seed + 5_000_000,
                prices=prices, networks=networks, weights=weights,
                criteria=['unit_price', 'reliability', 'charging_rate', 'travel_time', 'charge_available'])


def point_scores(scenario, charging, inputs):
    """Original lower-is-better weighted score; IDs break exact score ties."""
    users = sorted(scenario.initial)
    points = sorted({slot[0] for slot in scenario.availability})
    if set(inputs['prices']) != set(points) or set(inputs['weights']) != set(users):
        raise ValueError('V2VDisCS inputs must cover every EV and charging point')
    if any(not math.isfinite(price) or price <= 0 for price in inputs['prices'].values()):
        raise ValueError('V2VDisCS unit prices must be finite and positive')
    for weights in inputs['weights'].values():
        if (len(weights) != 5 or any(not math.isfinite(w) or w < 0 for w in weights)
                or not math.isclose(sum(weights), 1, abs_tol=1e-12)):
            raise ValueError('Each EV needs five nonnegative normalized weights')
    max_price = max(inputs['prices'].values())
    max_rate = max(charging['points'][cp]['rate_kwh_per_minute'] for cp in points)
    max_travel = max(math.floor(t) for values in scenario.travel_times.values() for t in values.values())
    scores = {}
    for ev in users:
        w = inputs['weights'][ev]
        scores[ev] = {}
        for cp in points:
            normalized_travel = math.floor(scenario.travel_times[ev][cp]) / max_travel if max_travel else 0
            scores[ev][cp] = (inputs['prices'][cp] / max_price * w[0]
                              + w[1]
                              + charging['points'][cp]['rate_kwh_per_minute'] / max_rate * w[2]
                              + normalized_travel * w[3]
                              + w[4])
    return scores


def v2v_discs(scenario):
    """Sequential score-ranked reachable assignment, then nearest completion.

    As upstream, reachability and free quota determine admission; fast quota
    and cumulative SLA feasibility are not tested. Charging tuples are computed
    for reporting only. Slot indices follow admission order, not availability.
    """
    points = sorted({slot[0] for slot in scenario.availability})
    charging = scenario.charging or generate_charging_parameters(scenario.initial, points, scenario.seed)
    inputs = scenario.v2v_inputs or generate_v2v_inputs(scenario.initial, points, charging, scenario.seed)
    scores = point_scores(scenario, charging, inputs)
    slots = {cp: sorted(slot for slot in scenario.availability if slot[0] == cp) for cp in points}
    raw, coalitions = {}, {cp: [] for cp in points}
    for ev in sorted(scenario.initial):
        user = charging['evs'][ev]
        for cp in sorted(points, key=lambda cp: (scores[ev][cp], cp)):
            index = len(coalitions[cp])
            if index >= len(slots[cp]):
                continue
            remaining = user['residual_kwh'] - scenario.distances[ev][cp] / user['km_per_kwh']
            if remaining <= 0:
                continue
            point = charging['points'][cp]
            energy = user['target_fraction'] * user['battery_kwh'] - remaining
            duration = math.ceil(energy / min(user['rate_kwh_per_minute'], point['rate_kwh_per_minute']))
            arrival = math.floor(scenario.travel_times[ev][cp])
            deadline = duration + user['sla_minutes'] - max(0, point['free_minutes'] - arrival)
            raw[ev] = slots[cp][index]
            coalitions[cp].append((ev, duration, energy, deadline))
            break
    final, fallback = complete_nearest(scenario, raw)
    stats = dict(raw_assigned_evs=len(raw), raw_unassigned_evs=len(scenario.initial) - len(raw),
                 fallback_assigned_evs=len(fallback),
                 raw_energy_kwh=sum(row[2] for rows in coalitions.values() for row in rows))
    result = Allocation(final, stats, dict(raw_slots=raw, fallback_slots=fallback,
                                         raw_coalitions=coalitions))
    scenario.validate_allocation(result)
    return result
