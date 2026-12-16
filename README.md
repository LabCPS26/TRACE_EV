# TRACE


## Run the sweeps

Each command runs 10 repetitions per setting with seeds 123–132 using the
included benchmark. All times are in minutes.

```bash
# Vary EV count; 30 charging points, 5 slots per point.
python -m src_TRACE.run_varying_EV --values 25 50 75 100 --stations 30 --q 5 --runs 10 --seed 123 --max-wait-minutes 15 --output-dir results/reproduced

# Vary slots per point; 50 EVs, 30 charging points.
python -m src_TRACE.run_varying_q --values 2 4 6 8 --ev 50 --stations 30 --runs 10 --seed 123 --max-wait-minutes 15 --output-dir results/reproduced

# Vary slots and EV count together at 5/6 occupancy: 50, 100, 150, 200 EVs.
python -m src_TRACE.run_varying_q_occupancy --values 2 4 6 8 --stations 30 --occupancy 5/6 --runs 10 --seed 123 --max-wait-minutes 15 --output-dir results/reproduced
```





## Recreate reference plots

Compact reference summaries and configurations are in `results/reference`.

```bash
python tools/plot_TRACE.py results/reference --sweep EV
python tools/plot_TRACE.py results/reference --sweep q
python tools/plot_TRACE.py results/reference --sweep q_occupancy
```



## Tests

```bash
python -m unittest discover -s tests -v
```
