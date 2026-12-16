"""Allocation-level minimization metrics; all time values are minutes."""
import math


def evaluate(scenario, allocation):
    scenario.validate_allocation(allocation)
    users = sorted(scenario.initial)
    prefs = scenario.preferences
    costs = [scenario.cost(ev, allocation.slots[ev]) for ev in users]
    initial_costs = [scenario.cost(ev, scenario.initial[ev]) for ev in users]
    travel = [scenario.travel_times[ev][allocation.slots[ev][0]] for ev in users]
    availability = [scenario.availability[allocation.slots[ev]] for ev in users]
    total = math.fsum(costs)
    return dict(
        total_start_minutes=total,
        mean_start_minutes=total / len(users),
        max_start_minutes=max(costs),
        total_travel_minutes=math.fsum(travel),
        mean_travel_minutes=math.fsum(travel) / len(users),
        mean_wait_after_arrival_minutes=math.fsum(max(0, w-t) for w, t in zip(availability, travel)) / len(users),
        mean_slot_availability_minutes=math.fsum(availability) / len(users),
        total_distance_km=math.fsum(scenario.distances[ev][allocation.slots[ev][0]] for ev in users),
        mean_point_rank=math.fsum(prefs[ev].index(allocation.slots[ev][0]) + 1 for ev in users) / len(users),
        reassigned_evs=sum(allocation.slots[ev] != scenario.initial[ev] for ev in users),
        changed_point_evs=sum(allocation.slots[ev][0] != scenario.initial[ev][0] for ev in users),
        cost_improved_evs=sum(c < old - 1e-9 for c, old in zip(costs, initial_costs)),
        cost_worsened_evs=sum(c > old + 1e-9 for c, old in zip(costs, initial_costs)),
        initial_minus_final_minutes=math.fsum(initial_costs) - total,
        distance_restriction_violations=sum(
            prefs[ev].index(allocation.slots[ev][0]) > prefs[ev].index(scenario.initial[ev][0])
            for ev in users),
        assigned_evs=len(users),
        empty_slots=len(scenario.availability) - len(users),
    )
