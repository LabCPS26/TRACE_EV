# Aggregate reference results

This directory contains three per-method aggregate summaries and their reviewed,
portable experiment configurations. They describe 120 sweep/run records
(110 unique inputs) and 840 allocation evaluations across three sweeps.

- `EV`: 25/50/75/100 EVs, 30 points, five slots per point.
- `q`: 50 EVs, 30 points, two/four/six/eight slots per point.
- `q_occupancy`: 50/100/150/200 EVs with matching quotas at occupancy 5/6.

Each setting uses ten seeds, 123–132. Slot availability is uniform [1,15] minutes.
Mean and standard error are recorded for each metric. Runtime depends on the
original execution environment and is not a portable performance guarantee.

The checked-in files are sufficient for `tools/plot_TRACE.py`. No PDF figures,
raw per-run rows, machine paths, or per-instance snapshots are included. To
regenerate full outputs and reports, follow the main `README.md` and write
them to `results/reproduced`. `tools/write_result_notes.py` requires those full
outputs rather than these aggregate-only reference files.
