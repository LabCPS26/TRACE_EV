"""Static EV-to-slot model. Distances are km; all times are minutes."""
from dataclasses import dataclass, field, replace
import math


@dataclass
class Allocation:
    slots: dict
    stats: dict = field(default_factory=dict)
    details: dict = field(default_factory=dict)


@dataclass
class Scenario:
    distances: dict  # EV -> {charging point: distance}
    travel_times: dict  # EV -> {charging point: travel minutes}
    availability: dict  # (charging point, slot index) -> minutes from time zero
    initial: dict  # EV -> physical slot
    seed: int = 123
    metadata: dict = field(default_factory=dict)
    charging: dict = field(default_factory=dict)  # original baseline energy/SLA inputs
    v2v_inputs: dict = field(default_factory=dict)  # independent prices and score weights

    def __post_init__(self):
        users = set(self.distances)
        points = {slot[0] for slot in self.availability}
        if not users or not points:
            raise ValueError('A scenario needs EVs and charging slots')
        if set(self.travel_times) != users or set(self.initial) != users:
            raise ValueError('Every EV must have travel data and an initial slot')
        if len(set(self.initial.values())) != len(users):
            raise ValueError('Initial slots must be unique')
        if not set(self.initial.values()) <= set(self.availability):
            raise ValueError('Initial allocation contains an unknown slot')
        for table in (self.distances, self.travel_times):
            for values in table.values():
                if set(values) != points:
                    raise ValueError('Every EV needs data for every charging point')
                if any(not math.isfinite(x) or x < 0 for x in values.values()):
                    raise ValueError('Distances and travel times must be finite and nonnegative')
        if any(not math.isfinite(x) or x < 0 for x in self.availability.values()):
            raise ValueError('Slot availability must be finite and nonnegative')

    @property
    def preferences(self):
        """Distance only; point ID breaks ties. No availability information."""
        return {ev: sorted(values, key=lambda cp: (values[cp], cp))
                for ev, values in self.distances.items()}

    def cost(self, ev, slot):
        return max(self.travel_times[ev][slot[0]], self.availability[slot])

    def acceptable_points(self, ev):
        """The initial point is included as the last acceptable preference."""
        pref = self.preferences[ev]
        return pref[:pref.index(self.initial[ev][0]) + 1]

    def validate_allocation(self, allocation, distance_restricted=False):
        slots = allocation.slots
        if set(slots) != set(self.initial):
            raise ValueError('An allocation must assign every EV exactly once')
        if len(set(slots.values())) != len(slots):
            raise ValueError('A charging slot cannot serve two EVs')
        if not set(slots.values()) <= set(self.availability):
            raise ValueError('Allocation contains an unknown slot')
        if distance_restricted:
            prefs = self.preferences
            for ev, slot in slots.items():
                if prefs[ev].index(slot[0]) > prefs[ev].index(self.initial[ev][0]):
                    raise ValueError('An EV moved below its initial point in its preference list')

    def with_initial(self, allocation, method):
        """Return a scenario using a validated allocator's exact physical slots.

        Distances, travel times, and frozen slot availability are unchanged.
        The original scenario and its initial ownership are not mutated.
        """
        self.validate_allocation(allocation)
        return replace(self, initial=dict(allocation.slots),
                       metadata={**self.metadata, 'initialization': method,
                                 'initialization_seed': None})
