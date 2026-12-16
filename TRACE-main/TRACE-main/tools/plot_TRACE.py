"""Plot mean outcomes and standard errors from TRACE summary CSV files."""
import argparse
import csv
import json
import os
from pathlib import Path
import tempfile

LABEL_FONT_SIZE = 18
TICK_FONT_SIZE = 15
LEGEND_FONT_SIZE = 13


def plot_all(output, sweep):
    os.environ.setdefault('MPLCONFIGDIR', tempfile.mkdtemp(prefix='trace-matplotlib-'))
    import matplotlib
    matplotlib.use('Agg')
    matplotlib.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42})
    import matplotlib.pyplot as plt
    output = Path(output)
    with (output / f'summary_varying_{sweep}.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    styles = {
        'PCL': dict(marker='o', linestyle='-', color='tab:blue'),
        'PCD': dict(marker='s', linestyle='--', color='tab:orange'),
        'PCG': dict(marker='^', linestyle=':', color='tab:green'),
        'V2VDisCS': dict(marker='P', linestyle='-.', color='tab:brown'),
        'OPTIMAL': dict(marker='D', linestyle='-', color='tab:red'),
        'OPTIMAL_DISTANCE': dict(marker='v', linestyle='--', color='tab:purple'),
        'TRACE': dict(marker='x', linestyle=':', color='black'),
        'INITIAL': dict(marker='+', linestyle='-.', color='tab:brown'),
    }
    for metric, label in (
        ('total_start_minutes', 'Sum of time until charging starts (min)'),
        ('mean_start_minutes', 'Mean time until charging starts (min)'),
        ('runtime_ms', 'Runtime (ms)'),
        ('gap_to_optimal_minutes', 'Total gap to unrestricted optimum (min)'),
    ):
        if metric == 'runtime_ms' and sweep != 'EV':
            continue
        figure, axis = plt.subplots(figsize=(8.5, 6))
        methods = list(dict.fromkeys(row['method'] for row in rows if row['metric'] == metric))
        for method in methods:
            values = sorted((row for row in rows if row['method'] == method and row['metric'] == metric),
                            key=lambda row: int(row['sweep_value']))
            axis.errorbar([int(row['sweep_value']) for row in values],
                          [float(row['mean']) for row in values],
                          yerr=[float(row['standard_error']) for row in values],
                          capsize=3, label='OPTIMAL*' if method == 'OPTIMAL_DISTANCE' else method,
                          markerfacecolor='none',
                          markersize=7, **styles.get(method, dict(marker='o')))
        axis.set_xlabel('Number of EVs' if sweep == 'EV' else
                        'Slots per charging point (fixed occupancy)' if sweep == 'q_occupancy'
                        else 'Slots per charging point', fontsize=LABEL_FONT_SIZE)
        if sweep == 'q_occupancy' and (output / 'config_varying_q_occupancy.json').exists():
            config = json.loads((output / 'config_varying_q_occupancy.json').read_text())
            settings = config['settings']
            factor = settings[0]['ev_count'] / settings[0]['slots_per_point']
            axis.set_xticks([setting['slots_per_point'] for setting in settings])
            axis.set_xlabel(f"Slots per charging point (occupancy = {100*settings[0]['occupancy']:.2f}%)",
                            fontsize=LABEL_FONT_SIZE)
            ev_axis = axis.secondary_xaxis('top', functions=(lambda q: q * factor, lambda n: n / factor))
            ev_axis.set_xticks([setting['ev_count'] for setting in settings])
            ev_axis.set_xlabel('Number of EVs', fontsize=LABEL_FONT_SIZE)
            ev_axis.tick_params(axis='x', labelsize=TICK_FONT_SIZE)
            ev_axis.xaxis.get_offset_text().set_fontsize(TICK_FONT_SIZE)
        axis.set_ylabel(label, fontsize=LABEL_FONT_SIZE)
        axis.tick_params(axis='both', labelsize=TICK_FONT_SIZE)
        axis.xaxis.get_offset_text().set_fontsize(TICK_FONT_SIZE)
        axis.yaxis.get_offset_text().set_fontsize(TICK_FONT_SIZE)
        axis.grid(alpha=.25)
        axis.legend(fontsize=LEGEND_FONT_SIZE, ncol=2 if sweep == 'q_occupancy' else 1)
        figure.tight_layout()
        figure.savefig(output / f'{metric}_varying_{sweep}.pdf')
        plt.close(figure)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--sweep', choices=['EV', 'q', 'q_occupancy'], default='EV')
    args = parser.parse_args()
    plot_all(args.output, args.sweep)
