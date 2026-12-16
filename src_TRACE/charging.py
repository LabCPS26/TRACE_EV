"""Seeded charging inputs needed only by the original baseline policies."""
import random


def generate_charging_parameters(users, points, seed):
    """Use upstream EV parameter ranges; point charging rates are 1 or 2 kWh/min.

    A separate random stream leaves distances, travel, and slot availability
    unchanged. Each point is fast with probability 1/3, matching the old mix in
    expectation. Upstream t_free_j defaults to zero; it is not a slot's sampled
    availability time. No pricing/type-based preference ordering is restored.
    """
    rng = random.Random(seed + 3_000_000)
    evs = {}
    for ev in sorted(users):
        evs[ev] = dict(rate_kwh_per_minute=2, battery_kwh=60,
                       target_fraction=.8, fast_quota_kwh=rng.randint(0, 60),
                       sla_minutes=rng.choice([10, 15]),
                       residual_kwh=rng.randint(10, 37), km_per_kwh=rng.randint(3, 5))
    cps = {cp: dict(rate_kwh_per_minute=2 if rng.random() < 1/3 else 1,
                    free_minutes=0) for cp in sorted(points)}
    return dict(seed=seed + 3_000_000, evs=evs, points=cps)
