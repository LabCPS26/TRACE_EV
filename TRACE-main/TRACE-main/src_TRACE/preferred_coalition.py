"""Original energy/SLA baselines with nearest-free-slot completion.


Selection never calls Scenario.cost and never sees sampled slot availability.
EV proposals remain distance-ordered. The original energy/deadline objectives
are preserved; PCD's DP corrects missing carry states and tracks quota explicitly.
"""
from fractions import Fraction
import math

from .charging import generate_charging_parameters
from .model import Allocation

SOURCE = dict(method='PCL/PCD/PCG', implementation='anonymous review version')


# Candidates have upstream's layout: (EV, charging duration, energy, deadline).
def compute_utility(coalition):
    """Original PCL coalition utility, including its infeasible-coalition branch."""
    if not coalition:
        return 0.0
    feasible = sum(row[1] for row in coalition) <= min(row[3] for row in coalition)
    if feasible:
        return sum(row[2] / row[3] for row in coalition)
    return -sum(row[3] / row[2] for row in coalition)


def pcg_coalition(candidates, q):
    """Original greedy energy/deadline priority with cumulative deadline tests."""
    chosen, elapsed = [], 0
    for row in sorted(candidates, key=lambda row: (-row[2] / row[3], row[0])):
        if len(chosen) >= q:
            break
        if elapsed + row[1] <= row[3]:
            chosen.append(row)
            elapsed += row[1]
    return chosen


def pcl_coalition(candidates, q):
    """Original ratio seed, single-member replacement pass, and removal pass.

    Sorted snapshots replace upstream's unordered set iteration. The utility,
    strict-improvement rule, one-pass structure, and optional removal are kept.
    """
    ordered = sorted(candidates, key=lambda row: (-row[2] / row[3], row[0]))
    chosen, excluded = set(ordered[:q]), set(ordered[q:])
    best_utility = compute_utility(sorted(chosen))
    for outgoing in sorted(chosen):
        replacement = None
        for incoming in sorted(excluded):
            trial = chosen - {outgoing} | {incoming}
            utility = compute_utility(sorted(trial))
            if utility > best_utility:
                best_utility, replacement = utility, incoming
        if replacement is not None:
            chosen = chosen - {outgoing} | {replacement}
            excluded = excluded - {replacement} | {outgoing}
    for outgoing in sorted(chosen):
        trial = chosen - {outgoing}
        utility = compute_utility(sorted(trial))
        if utility > best_utility:
            best_utility, chosen = utility, trial
    return sorted(chosen)


def pcd_coalition(candidates, q):
    """Maximize transferred energy in the original energy/deadline schedule.

    Process candidates in descending energy/deadline order. A DP state records
    exact elapsed integer minutes AND admitted count; its value is exact energy.
    Each candidate is either skipped (state retained) or appended if its deadline
    and quota permit. Unlike upstream, infeasible take transitions cannot erase
    a legal skip state. This solves that ordered-coalition problem, not arbitrary
    charging-order optimization or TRACE's charging-start-time objective.
    """
    if q <= 0 or not candidates:
        return []
    ordered = sorted(candidates, key=lambda row: (-row[2] / row[3], row[0]))
    states = {(0, 0): (Fraction(0), ())}
    for row in ordered:
        updated = dict(states)
        for (elapsed, count), (energy, selected) in sorted(states.items()):
            finish = elapsed + row[1]
            if count >= q or finish > row[3]:
                continue
            key = (finish, count + 1)
            value = energy + Fraction(str(row[2]))
            previous = updated.get(key)
            if previous is None or value > previous[0]:
                updated[key] = value, selected + (row,)
        states = updated
    key = max(states, key=lambda key: (states[key][0], -key[0], -key[1]))
    return list(states[key][1])


def _candidate(scenario, charging, ev, cp):
    """Upstream battery/fast-quota eligibility, energy, duration, effective SLA."""
    user, point = charging['evs'][ev], charging['points'][cp]
    residual = user['residual_kwh'] - scenario.distances[ev][cp] / user['km_per_kwh']
    if residual <= 0:
        return None
    energy = round(user['target_fraction'] * user['battery_kwh'] - residual, 1)
    if energy <= 0:
        return None
    if point['rate_kwh_per_minute'] == 2 and user['fast_quota_kwh'] <= energy:
        return None
    duration = math.ceil(energy / min(user['rate_kwh_per_minute'], point['rate_kwh_per_minute']))
    arrival = math.floor(scenario.travel_times[ev][cp])
    deadline = duration + user['sla_minutes'] - max(0, point['free_minutes'] - arrival)
    if deadline <= 0:
        return None
    return ev, duration, energy, deadline


def complete_nearest(scenario, raw):
    """Preserve raw matches; fill remaining EVs by nearest free physical slot.

    EV-ID order, then (distance, point ID, slot ID) determine the fallback.
    It does not optimize charging-start time or enforce the original SLA/battery
    constraints. All raw and fallback slot assignments are saved for inspection.
    """
    slots = dict(raw)
    if not set(slots) <= set(scenario.initial):
        raise ValueError('Raw assignment contains an unknown EV')
    if len(set(slots.values())) != len(slots) or not set(slots.values()) <= set(scenario.availability):
        raise ValueError('Raw assignment has duplicate or unknown physical slots')
    remaining = set(scenario.availability) - set(slots.values())
    fallback = {}
    for ev in sorted(set(scenario.initial) - set(slots)):
        if not remaining:
            raise ValueError('Insufficient free slots to complete the raw baseline assignment')
        slot = min(remaining, key=lambda slot: (scenario.distances[ev][slot[0]], slot))
        slots[ev] = fallback[ev] = slot
        remaining.remove(slot)
    return slots, fallback


def preferred_coalition(scenario, method):
    """Original proposal/reconsideration process, then the authorized fallback."""
    selectors = {'PCD': pcd_coalition, 'PCG': pcg_coalition, 'PCL': pcl_coalition}
    if method not in selectors:
        raise ValueError('Coalition method must be PCD, PCG, or PCL')
    charging = scenario.charging or generate_charging_parameters(
        scenario.initial, {slot[0] for slot in scenario.availability}, scenario.seed)
    # Only original physical eligibility filters the distance-ordered lists.
    candidates = {ev: {cp: row for cp in prefs
                       if (row := _candidate(scenario, charging, ev, cp)) is not None}
                  for ev, prefs in scenario.preferences.items()}
    preferences = {ev: list(rows) for ev, rows in candidates.items()}
    next_point = {ev: 0 for ev in preferences}
    slots_by_point = {}
    for slot in sorted(scenario.availability):
        slots_by_point.setdefault(slot[0], []).append(slot)
    held = {cp: [] for cp in slots_by_point}
    stats = dict(proposal_rounds=0, proposals=0, coalition_updates=0)
    while True:
        matched = {row[0] for coalition in held.values() for row in coalition}
        proposers = sorted(ev for ev in preferences
                           if ev not in matched and next_point[ev] < len(preferences[ev]))
        if not proposers:
            break
        proposals = {}
        for ev in proposers:
            cp = preferences[ev][next_point[ev]]
            next_point[ev] += 1
            proposals.setdefault(cp, []).append(candidates[ev][cp])
            stats['proposals'] += 1
        stats['proposal_rounds'] += 1
        for cp in sorted(proposals):
            held[cp] = selectors[method](held[cp] + proposals[cp], len(slots_by_point[cp]))
            stats['coalition_updates'] += 1
    # Upstream produces point assignments, not physical slots. Preserve its
    # output sequence for PCG/PCD; PCL uses deterministic EV-ID order. Map to
    # slot index order without looking at sampled availability or TRACE costs.
    raw = {row[0]: slot for cp in sorted(held)
           for row, slot in zip(held[cp], slots_by_point[cp])}
    completed, fallback = complete_nearest(scenario, raw)
    stats.update(raw_assigned_evs=len(raw), raw_unassigned_evs=len(scenario.initial) - len(raw),
                 fallback_assigned_evs=len(fallback),
                 raw_energy_kwh=sum(row[2] for coalition in held.values() for row in coalition),
                 raw_coalition_utility=sum(compute_utility(coalition) for coalition in held.values()))
    result = Allocation(completed, stats, dict(raw_slots=raw, fallback_slots=fallback,
                        raw_coalitions={cp: list(rows) for cp, rows in held.items()}))
    scenario.validate_allocation(result)
    return result


def pcl(scenario):
    return preferred_coalition(scenario, 'PCL')


def pcd(scenario):
    return preferred_coalition(scenario, 'PCD')


def pcg(scenario):
    return preferred_coalition(scenario, 'PCG')
