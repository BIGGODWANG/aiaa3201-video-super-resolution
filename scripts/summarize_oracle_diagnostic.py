"""Summarize the development-only frozen-expert oracle experiment without inference."""
import csv
import json
import os
from pathlib import Path

import numpy as np
os.environ.setdefault('MPLCONFIGDIR', str(Path('tmp/matplotlib_oracle').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    root = Path('results/part3_complete/oracle_development')
    verified = json.loads((root / 'verification.json').read_text())
    assert verified['complete'] and verified['frames'] == 112 and verified['metric_rows'] == 1120
    with (root / 'summary.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    lookup = {(r['scene'], r['condition'], r['method']): r for r in rows}
    diagnostics = list(csv.DictReader((root / 'frame_diagnostics.csv').open()))
    detail = {}
    for scene in ['all', 'calendar', 'foliage', 'walk', 'city']:
        for condition in ['clean', 'stress']:
            group = [r for r in diagnostics if r['condition'] == condition and
                     (scene == 'all' or r['scene'] == scene)]
            values = {k: float(np.mean([float(r[k]) for r in group])) for k in list(group[0])[4:]}
            values['oracle_gain_share_expert_worse'] = values['mse_gain_from_expert_worse'] / values['oracle_total_mse_gain']
            values['oracle_gain_share_probability_blocked'] = values['oracle_gain_where_probability_blocked'] / values['oracle_total_mse_gain']
            detail[scene + '/' + condition] = values
    (root / 'diagnostic_summary.json').write_text(json.dumps(detail, indent=2))
    methods = ['realesrgan', 'mean50', 'learned_gate_only', 'full_system',
               'oracle_local7_expert_better', 'oracle_local7', 'oracle_blend']
    labels = ['Real-ESRGAN', '50/50 average', 'Learned gate only', 'Current full system',
              'Local 7x7 oracle + expert-better filter*', 'Local 7x7 oracle*', 'Per-pixel RGB oracle*']
    plt.rcParams.update({'font.size': 9})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, condition in zip(axes, ['clean', 'stress']):
        baseline = float(lookup['all', condition, 'basicvsr_pp']['psnr'])
        gains = [float(lookup['all', condition, m]['psnr']) - baseline for m in methods]
        colors = ['#8e8e8e', '#8e8e8e', '#477dad', '#477dad', '#d89e45', '#d89e45', '#6b9d6e']
        ax.barh(labels, gains, color=colors)
        ax.axvline(0, color='black', lw=.7)
        ax.set_title(f'{condition.capitalize()} inputs: 56 frames')
        ax.set_xlabel('Mean PSNR change vs BasicVSR++ (dB)')
        for i, gain in enumerate(gains):
            ax.text(gain + .035, i, f'{gain:+.3f}', va='center', ha='left', fontsize=8,
                    color='white' if gain < -.15 else 'black')
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo - .35, hi + .35)
    axes[0].invert_yaxis()
    fig.suptitle('Frozen-expert complementarity diagnosis on development crops')
    fig.text(.015, .015, '* GT-dependent, nondeployable diagnostics. Local 7x7 weights are not a global optimum.\n'
             'All four scenes were used for gate training/calibration; these are not held-out test scores.', fontsize=8)
    fig.tight_layout(rect=(0, .10, 1, .94))
    fig.savefig(root / 'psnr_complementarity.png', dpi=180)
    plt.close(fig)
    print('112 frames / 1120 metric rows verified; chart and diagnostic summaries saved.')


if __name__ == '__main__':
    main()
