# Benchmark inputs

| File | Contents |
|---|---|
| combined_data_jd200_1.csv | Node IDs/types and benchmark coordinates. `c` nodes are sampled as EVs, `f` as charging points; `d` is excluded. |
| distance_matrix_jd200_1.csv | Directed pairwise distances in metres. |
| time_matrix_jd200_1.csv | Directed pairwise travel durations in minutes. |

The implementation converts metres to kilometres. It uses the matrix times
without implicit scaling. The benchmark has 200 candidate EV nodes and 100
candidate charging-point nodes. Those node interpretations form the experiment
model; the data do not specify actual EV routes or a physical charging network.

SHA256SUMS records the exact included CSV bytes.
