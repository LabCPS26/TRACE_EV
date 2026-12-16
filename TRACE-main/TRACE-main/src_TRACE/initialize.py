"""Reproducible instances from local distance/time matrices or synthetic data."""
import csv
import math
from pathlib import Path
import random

from .model import Scenario
from .charging import generate_charging_parameters
from .v2v_dis import generate_v2v_inputs

DATA_DIR = Path(__file__).resolve().parents[1] / 'data'
MAX_WAIT_MINUTES = 15.0


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f'{name} must be a positive integer')


def _read_matrix(path, rows, columns, scale):
    result = {}
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        row_key = reader.fieldnames[0]
        for row in reader:
            source = int(row[row_key])
            if source in rows:
                for target in columns:
                    result[source, target] = float(row[str(target)]) * scale
    return result


def generate_scenario(n_ev=25, stations=30, q=5, seed=123,
                      base_file='jd200_1', data_dir=DATA_DIR,
                      time_scale=1.0, distance_scale=1.0, synthetic=False,
                      max_wait_minutes=MAX_WAIT_MINUTES):
    """Sample all slots once, with independent local random-number streams.

    Dataset distances are meters and times minutes. Scale defaults preserve
    those physical units (distance is converted to km). The old KATCH /15
    scaling is deliberately not implicit. 'Detour' is the EV-to-point distance
    proxy: this dataset has no EV destination/route for true route deviation.
    """
    for value, name in ((n_ev, 'EV count'), (stations, 'stations'), (q, 'q')):
        _positive_integer(value, name)
    if n_ev > stations * q:
        raise ValueError('TRACE requires an initial slot for every EV: increase stations or q')
    if any(not math.isfinite(x) or x <= 0 for x in (time_scale, distance_scale)):
        raise ValueError('Matrix scales must be finite and positive')
    if (isinstance(max_wait_minutes, bool) or not math.isfinite(max_wait_minutes)
            or not 1 <= max_wait_minutes <= MAX_WAIT_MINUTES):
        raise ValueError('Maximum slot availability must be between 1 and 15 minutes')
    rng = random.Random(seed)
    if synthetic:
        ev_global = list(range(n_ev))
        cp_global = list(range(stations))
        ev_positions = [(rng.uniform(0, 30), rng.uniform(0, 30)) for _ in ev_global]
        cp_positions = [(rng.uniform(0, 30), rng.uniform(0, 30)) for _ in cp_global]
        distances = {ev: {cp: math.dist(ev_positions[ev], cp_positions[cp]) * distance_scale
                          for cp in cp_global} for ev in ev_global}
        times = {ev: {cp: distances[ev][cp] / distance_scale / .5 * time_scale
                      for cp in cp_global} for ev in ev_global}
    else:
        data_dir = Path(data_dir)
        with (data_dir / f'combined_data_{base_file}.csv').open(newline='') as stream:
            records = list(csv.DictReader(stream))
        ev_pool = [int(row['ID']) for row in records if row['type'] == 'c']
        cp_pool = [int(row['ID']) for row in records if row['type'] == 'f']
        if n_ev > len(ev_pool) or stations > len(cp_pool):
            raise ValueError(f'Dataset supports at most {len(ev_pool)} EVs and {len(cp_pool)} charging points')
        ev_global = rng.sample(ev_pool, n_ev)
        cp_global = rng.sample(cp_pool, stations)
        distance_matrix = _read_matrix(data_dir / f'distance_matrix_{base_file}.csv',
                                       set(ev_global), cp_global, distance_scale / 1000)
        time_matrix = _read_matrix(data_dir / f'time_matrix_{base_file}.csv',
                                   set(ev_global), cp_global, time_scale)
        distances = {ev: {cp: distance_matrix[gid, cid] for cp, cid in enumerate(cp_global)}
                     for ev, gid in enumerate(ev_global)}
        times = {ev: {cp: time_matrix[gid, cid] for cp, cid in enumerate(cp_global)}
                 for ev, gid in enumerate(ev_global)}
    if any(not math.isfinite(x) or x < 0
           for table in (distances, times) for values in table.values() for x in values.values()):
        raise ValueError('Selected matrix entries must be finite and nonnegative')
    max_travel = max(x for values in times.values() for x in values.values())
    slots = [(cp, index) for cp in range(stations) for index in range(q)]
    waiting_rng = random.Random(seed + 1_000_000)
    availability = {slot: waiting_rng.uniform(1, max_wait_minutes) for slot in slots}
    initial_rng = random.Random(seed + 2_000_000)
    initial_slots = initial_rng.sample(slots, n_ev)
    initial = dict(enumerate(initial_slots))
    charging = generate_charging_parameters(initial, range(stations), seed)
    return Scenario(distances, times, availability, initial, seed, dict(
        source='synthetic' if synthetic else base_file,
        ev_global_ids=ev_global, cp_global_ids=cp_global,
        max_travel_minutes=max_travel, time_scale=time_scale, distance_scale=distance_scale,
        availability_min_minutes=1.0, availability_max_minutes=float(max_wait_minutes),
        availability_seed=seed + 1_000_000, initialization_seed=seed + 2_000_000,
        initialization='random',
        participation='all EVs; compliant/noncompliant distinction not yet modeled'),
        charging=charging, v2v_inputs=generate_v2v_inputs(initial, range(stations), charging, seed))
