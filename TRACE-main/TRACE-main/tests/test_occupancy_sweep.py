"""Exact-occupancy scaling, saved settings, and early input validation."""
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

from src_TRACE.runner_common import run_experiment


class OccupancySweepTests(unittest.TestCase):
    def test_ratio_scales_ev_count_with_quota_exactly(self):
        with tempfile.TemporaryDirectory() as folder:
            path = run_experiment('q_occupancy', ['--values', '2', '4', '--stations', '3',
                '--runs', '1', '--synthetic', '--occupancy', '5/6', '--no-plots', '--output-dir', folder])
            with path.open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 14)
            for row in rows:
                self.assertEqual(int(row['ev_count']), {2: 5, 4: 10}[int(row['slots_per_point'])])
                self.assertAlmostEqual(float(row['occupancy']), 5/6)
                self.assertEqual(int(row['assigned_evs']), int(row['ev_count']))
            config = json.loads((Path(folder) / 'config_varying_q_occupancy.json').read_text())
            self.assertEqual(config['occupancy'], '5/6')
            self.assertEqual([s['ev_count'] for s in config['settings']], [5, 10])
            self.assertEqual([s['total_slots'] for s in config['settings']], [6, 12])
            for q, n in ((2, 5), (4, 10)):
                data = json.loads((Path(folder) / f'instances_q_occupancy/value_{q}_seed_123.json').read_text())
                self.assertEqual(len(data['initial']), n)
                self.assertEqual(data['initial'], data['allocations']['PCL'])
                self.assertEqual(data['metadata']['target_occupancy'], '5/6')
                self.assertTrue(all(1 <= slot['availability_minutes'] <= 15 for slot in data['slots']))

    def test_decimal_occupancy_and_full_occupancy(self):
        for occupancy, stations, values, expected in [('0.8', 5, ['1', '2'], [4, 8]), ('1', 2, ['1'], [2])]:
            with self.subTest(occupancy=occupancy), tempfile.TemporaryDirectory() as folder:
                path = run_experiment('q_occupancy', ['--values', *values, '--stations', str(stations),
                    '--occupancy', occupancy, '--runs', '1', '--synthetic', '--no-plots', '--output-dir', folder])
                with path.open(newline='') as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(sorted({int(r['ev_count']) for r in rows}), expected)
                self.assertTrue(all(abs(float(r['occupancy']) - float(occupancy)) < 1e-12 for r in rows))

    def test_invalid_and_nonintegral_occupancies_fail_before_output(self):
        for occupancy in ('0', '-0.2', '1.1', 'nan', '1/0', '0.7'):
            with self.subTest(occupancy=occupancy), tempfile.TemporaryDirectory() as folder:
                destination = Path(folder) / 'not_created'
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    run_experiment('q_occupancy', ['--values', '1', '--stations', '3',
                        '--occupancy', occupancy, '--synthetic', '--no-plots', '--output-dir', str(destination)])
                self.assertFalse(destination.exists())

    def test_dataset_limit_is_checked_before_any_result_file(self):
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / 'not_created'
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                run_experiment('q_occupancy', ['--values', '2', '10', '--stations', '30',
                    '--occupancy', '5/6', '--no-plots', '--output-dir', str(destination)])
            self.assertFalse(destination.exists())

    def test_matching_anchor_reproduces_fixed_ev_quota_sweep(self):
        with tempfile.TemporaryDirectory() as folder:
            common = ['--values', '2', '--ev', '5', '--stations', '3', '--runs', '1',
                      '--synthetic', '--no-plots', '--output-dir', folder]
            run_experiment('q', common)
            run_experiment('q_occupancy', common)
            base = json.loads((Path(folder) / 'instances_q/value_2_seed_123.json').read_text())
            scaled = json.loads((Path(folder) / 'instances_q_occupancy/value_2_seed_123.json').read_text())
            for key in ('allocations', 'slots', 'distances_km', 'travel_minutes', 'charging_parameters', 'v2v_inputs'):
                self.assertEqual(base[key], scaled[key])


if __name__ == '__main__':
    unittest.main()
