"""Make the appendix figure from aggregated counts (no private examples)."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--stats', type=Path, required=True)
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()
stats = json.loads(args.stats.read_text(encoding='utf-8-sig'))
official = stats['official_training']
rma_pools = stats['rma_by_pool']
original = stats['test_by_condition']['original']
stretched = stats['test_by_condition']['stretched']
assert official['n'] == 70000
assert sum(pool['n'] for pool in rma_pools.values()) == 70000
assert original['n'] == stretched['n'] == 100
assert {str(int(k) + 4): v for k, v in original['hist'].items()} == stretched['hist']

our_hist = Counter()
for pool in rma_pools.values():
    our_hist.update({int(k): n for k, n in pool['hist'].items()})
bricknet_hist = {int(k): n for k, n in official['hist'].items()}

def training_binned(hist):
    bins = [(1, 10)] + [(lo, lo + 9) for lo in range(11, 91, 10)] + [(91, 99), (100, 100)]
    labels = [f'{lo}-{hi}' if lo != hi else str(lo) for lo, hi in bins]
    values = [sum(hist.get(k, 0) for k in range(lo, hi + 1)) / 700 for lo, hi in bins]
    assert abs(sum(values) - 100) < 1e-8
    return labels, values

labels, a = training_binned(bricknet_hist)
_, b = training_binned(our_hist)
gray = '#7e8794'
blue = '#2c67a4'
ink = '#283342'
grid = '#e5eaf0'
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9.5,
    'pdf.fonttype': 42,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.edgecolor': ink,
    'axes.labelcolor': ink,
    'xtick.color': ink,
    'ytick.color': ink,
    'text.color': ink,
    'savefig.facecolor': 'white',
})
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.3, 6.2), gridspec_kw={'height_ratios': [1, 1.08]})
fig.subplots_adjust(left=.105, right=.985, top=.93, bottom=.085, hspace=.56)

x = np.arange(len(labels))
w = .39
ax1.bar(x - w / 2, a, w, color=gray, label='BrickNet subset (70k)', zorder=3)
ax1.bar(x + w / 2, b, w, color=blue, label='OurData / RMA (70k)', zorder=3)
ax1.set_title('(a) Training assembly lengths', loc='left', fontsize=11.5, fontweight='bold', pad=9)
ax1.set_xticks(x, labels, rotation=0, fontsize=8)
ax1.set_ylim(0, 64)
ax1.set_ylabel('Training examples (%)')
ax1.set_xlabel('Bricks per assembly (100 = retained length cap)')
ax1.set_yticks([0, 10, 20, 30, 40, 50, 60])
ax1.grid(axis='y', color=grid, linewidth=.8, zorder=0)
ax1.legend(frameon=False, ncol=2, loc='upper left', fontsize=8.5)
ax1.text(x[-1] - w / 2, a[-1] + 1.1, f'{a[-1]:.1f}%', ha='center', fontsize=8, color=ink)
ax1.text(x[-1] + w / 2, b[-1] + 1.1, f'{b[-1]:.1f}%', ha='center', fontsize=8, color=ink)

hist_o = {int(k): v for k, v in original['hist'].items()}
hist_s = {int(k): v for k, v in stretched['hist'].items()}
ks = np.arange(min(hist_o | hist_s), max(hist_o | hist_s) + 1)
peak=max(max(hist_o.values()),max(hist_s.values()))
ax2.bar(ks - w / 2, [hist_o.get(k, 0) for k in ks], w, color=gray,
        label=f"Original (mean {original['mean']:.2f})", zorder=3)
ax2.bar(ks + w / 2, [hist_s.get(k, 0) for k in ks], w, color=blue,
        label=f"Stretched (mean {stretched['mean']:.2f})", zorder=3)
ax2.set_title('(b) Test target lengths (100 works)', loc='left', fontsize=11.5, fontweight='bold', pad=9)
ax2.set_xlim(ks[0]-.7,ks[-1]+.7)
ax2.set_ylim(0,peak*1.3)
ax2.set_xticks(ks)
ax2.set_yticks(np.arange(0, peak*1.3, 5 if peak<50 else 10))
ax2.set_ylabel('Works (of 100)')
ax2.set_xlabel('Target-module bricks (including the supplied first brick)')
ax2.grid(axis='y', color=grid, linewidth=.8, zorder=0)
ax2.axvline(original['mean'], ymax=.86, color=gray, linestyle='--', linewidth=1)
ax2.axvline(stretched['mean'], ymax=.86, color=blue, linestyle='--', linewidth=1)
ax2.annotate('', xy=(stretched['mean'] - .08, peak*1.12), xytext=(original['mean'] + .08, peak*1.12),
             arrowprops={'arrowstyle': '-|>', 'color': ink, 'lw': 1.4})
ax2.text((original['mean']+stretched['mean'])/2, peak*1.16, '+4 bricks for every work', ha='center', fontsize=9)
ax2.legend(frameon=False, ncol=1, loc='upper right', fontsize=8.5)

out = args.out
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out)
fig.savefig(out.with_suffix('.png'), dpi=180)
print(out)
