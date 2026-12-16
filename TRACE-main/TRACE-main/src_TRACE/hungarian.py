"""Exact rectangular Hungarian solver for minimum additive assignment cost."""
from dataclasses import dataclass
from fractions import Fraction
from math import lcm


@dataclass(frozen=True)
class AssignmentOptimum:
    slots: dict
    objective: Fraction
    status: str = 'optimal'
    integer_scale: int = 1


def solve_minimum_cost(allowed_costs):
    """Minimize additive legal costs with rectangular Hungarian matching.

    Each physical slot is a column. Every EV must receive a distinct physical
    slot. Decimal costs are scaled to exact rational/integer values. Omitted
    pairs are forbidden and infeasible inputs raise ValueError. The internal
    forbidden-pair sentinel exceeds every possible legal objective difference.
    """
    values = {user: {slot: value if isinstance(value, Fraction) else Fraction(str(value))
                     for slot, value in options.items()}
              for user, options in allowed_costs.items()}
    if any(not options for options in values.values()):
        raise ValueError('Each user needs at least one allowed choice')
    if not values:
        return AssignmentOptimum({}, Fraction(0), 'optimal', 1)
    users = list(values)
    slots = list(dict.fromkeys(slot for options in values.values() for slot in options))
    if None in slots:
        raise ValueError('Every EV must receive a physical slot')
    n, m = len(users), len(slots)
    if n > m:
        raise ValueError('No assignment satisfies the supplied allowed choices')
    scale = 1
    for options in values.values():
        for value in options.values():
            scale = lcm(scale, value.denominator)
    bound = max(abs(int(value * scale)) for options in values.values() for value in options.values())
    forbidden = (2 * n + 1) * bound + 1
    costs = []
    for user in users:
        row = []
        for slot in slots:
            row.append(int(values[user][slot] * scale) if slot in values[user] else forbidden)
        costs.append(row)

    # Shortest augmenting paths with row/column potentials: O(n^2 * m).
    row_potential, col_potential = [0] * (n + 1), [0] * (m + 1)
    matched_row, previous = [0] * (m + 1), [0] * (m + 1)
    for row in range(1, n + 1):
        matched_row[0] = row
        column = 0
        distance, used = [None] * (m + 1), [False] * (m + 1)
        while True:
            used[column] = True
            active_row = matched_row[column]
            delta, next_column = None, 0
            for candidate in range(1, m + 1):
                if used[candidate]:
                    continue
                reduced = costs[active_row - 1][candidate - 1] - row_potential[active_row] - col_potential[candidate]
                if distance[candidate] is None or reduced < distance[candidate]:
                    distance[candidate], previous[candidate] = reduced, column
                if delta is None or distance[candidate] < delta:
                    delta, next_column = distance[candidate], candidate
            for candidate in range(m + 1):
                if used[candidate]:
                    row_potential[matched_row[candidate]] += delta
                    col_potential[candidate] -= delta
                elif distance[candidate] is not None:
                    distance[candidate] -= delta
            column = next_column
            if matched_row[column] == 0:
                break
        while column:
            predecessor = previous[column]
            matched_row[column] = matched_row[predecessor]
            column = predecessor
    allocation = {}
    cost = 0
    for column in range(1, m + 1):
        if not matched_row[column]:
            continue
        row = matched_row[column] - 1
        if costs[row][column - 1] == forbidden:
            raise ValueError('No assignment satisfies the supplied allowed choices')
        allocation[users[row]] = slots[column - 1]
        cost += costs[row][column - 1]
    objective = sum((values[user][slot] for user, slot in allocation.items()), Fraction(0))
    if len(allocation) != n or cost != -col_potential[0] or objective != Fraction(cost, scale):
        raise RuntimeError('Hungarian objective disagrees with decoded allocation')
    return AssignmentOptimum(allocation, objective, 'optimal', scale)
