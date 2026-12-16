"""Direct allocation baselines: no trading or graph reassignment."""
from .hungarian import solve_minimum_cost
from .model import Allocation


def initial_allocation(scenario):
    return Allocation(dict(scenario.initial))


def distance_greedy(scenario):
    """Serial distance-only assignment, EV-ID order; lowest slot ID breaks ties.

    Does not inspect slot availability, travel-time cost, or initial endowments.
    This is a simple policy comparator, not an optimal distance assignment.
    """
    remaining = set(scenario.availability)
    preferences = scenario.preferences
    final = {}
    for ev in sorted(scenario.initial):
        chosen = min(remaining, key=lambda slot: (preferences[ev].index(slot[0]), slot))
        final[ev] = chosen
        remaining.remove(chosen)
    return Allocation(final)


def minimum_cost(scenario, distance_restricted=False):
    """Direct global min-sum assignment, optionally using TRACE's rank bounds.

    The restricted result is a fair feasible-set lower bound for TRACE. Neither
    variant restricts an EV's charging-start time relative to its initial time.
    """
    preferences = scenario.preferences
    costs = {}
    for ev in scenario.initial:
        acceptable = set(preferences[ev])
        if distance_restricted:
            acceptable = set(preferences[ev][:preferences[ev].index(scenario.initial[ev][0]) + 1])
        costs[ev] = {slot: scenario.cost(ev, slot) for slot in scenario.availability
                     if slot[0] in acceptable}
    solution = solve_minimum_cost(costs)
    allocation = Allocation(solution.slots)
    scenario.validate_allocation(allocation, distance_restricted)
    return allocation
