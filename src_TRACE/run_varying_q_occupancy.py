"""Increase charging quota and EV count together at fixed occupancy."""
import sys
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src_TRACE.runner_common import run_experiment

if __name__ == '__main__':
    run_experiment('q_occupancy')
