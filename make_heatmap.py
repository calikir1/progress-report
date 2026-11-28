"""Per-condition PSNR gain over bicubic on the fixed degraded test set, one heatmap per model.

Reads the eval_<name>.csv files written by evaluate.py and averages over Set5/Set14/B100,
weighted by the number of images (so it is the mean over all 119 images per condition).

python make_heatmap.py --results /content/runs/results --methods clean degraded degaware_mix
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BLURS = (0.5, 1.0, 2.0)
NOISES = (0, 5, 10)

ap = argparse.ArgumentParser()
ap.add_argument('--results', default='results')
ap.add_argument('--methods', nargs='+', required=True, help='run names, e.g. clean degraded degaware_mix')
ap.add_argument('--labels', nargs='*', help='display names, same order as --methods')
ap.add_argument('--out', default='results/figures/heatmap_gain.png')
args = ap.parse_args()


def grid(name):
    rows = list(csv.DictReader(open(Path(args.results) / f'eval_{name}.csv')))
    g = np.zeros((len(BLURS), len(NOISES)))
    for i, b in enumerate(BLURS):
        for j, n in enumerate(NOISES):
            cond = f'b{b}_n{n}_q75'
            rs = [r for r in rows if r['condition'] == cond]
            w = np.array([float(r['n']) for r in rs])
            p = np.array([float(r['psnr']) for r in rs])
            g[i, j] = (w * p).sum() / w.sum()
    return g


base = grid('bicubic')
labels = args.labels or args.methods
gains = [grid(m) - base for m in args.methods]
vmax = max(np.abs(g).max() for g in gains)

fig, axes = plt.subplots(1, len(gains), figsize=(1.75 * len(gains) + 0.6, 2.0), squeeze=False)
for ax, g, lab in zip(axes[0], gains, labels):
    im = ax.imshow(g, cmap='RdBu', vmin=-vmax, vmax=vmax)
    for i in range(g.shape[0]):
        for j in range(g.shape[1]):
            ax.text(j, i, f'{g[i, j]:+.2f}', ha='center', va='center', fontsize=8,
                    color='white' if abs(g[i, j]) > 0.6 * vmax else 'black')
    ax.set_xticks(range(len(NOISES)), [str(n) for n in NOISES], fontsize=8)
    ax.set_yticks(range(len(BLURS)), [str(b) for b in BLURS], fontsize=8)
    ax.set_xlabel('noise $\\sigma_n$', fontsize=8)
    ax.set_title(lab, fontsize=9)
axes[0][0].set_ylabel('blur $\\sigma_b$', fontsize=8)
for ax in axes[0][1:]:
    ax.set_yticks([])
cb = fig.colorbar(im, ax=axes[0].tolist(), shrink=0.85, pad=0.02)
cb.set_label('PSNR gain over bicubic (dB)', fontsize=8)
cb.ax.tick_params(labelsize=7)
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(args.out, dpi=300, bbox_inches='tight')

out_csv = Path(args.out).with_suffix('.csv')
with open(out_csv, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['method', 'sigma_blur', 'sigma_noise', 'gain_db'])
    for m, g in zip(args.methods, gains):
        for i, b in enumerate(BLURS):
            for j, n in enumerate(NOISES):
                w.writerow([m, b, n, f'{g[i, j]:.4f}'])
print('saved', args.out, 'and', out_csv)
