"""Figure 2: maintenance arms over time on both participants (T15 speech, A2 recipe; H2 handwriting, T15-A2 recipe).

Reads only committed per-session results: paper/results/t15_arms_v4_A2/selfcal_*.csv and
paper/results/h2_run1/h2_selfcal_*_A2recipe.csv (+ each run's frozen per-sentence file for session days).
Writes paper/figures/fig2_arms.{png,pdf}.
Usage: .venv/bin/python -I paper/fig_arms.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
# validated categorical slots (dataviz reference palette, fixed order); frozen is the recessive gray reference
ARMS = [('frozen', 'Frozen', '#9a9994'), ('supervised', 'All labels', '#2a78d6'), ('sup20', '20 labels / session', '#eb6834'),
        ('selflex', 'Label-free, gated', '#1baf7a'), ('naive', 'Label-free, unguarded', '#eda100')]


def days(frozen_csv):
    return {r['session']: int(r['day']) for r in csv.DictReader(open(frozen_csv))}


def load(path, day):
    rows = list(csv.DictReader(open(path)))
    return [(day[r['session']], float(r['per_after']), float(r['per_frozen'])) for r in rows]


panels = [
    ('a   T15 · attempted speech', ROOT / 'chrono_frozen.csv', ROOT / 'results/t15_arms_v4_A2', 'selfcal_{}.csv', 'Phoneme error rate'),
    ('b   T5 (FALCON H2) · attempted handwriting', ROOT / 'results/h2_run1/h2_frozen.csv', ROOT / 'results/h2_run1',
     'h2_selfcal_{}_A2recipe.csv', 'Character error rate'),
]
plt.rcParams.update({'font.size': 8.5, 'font.family': 'DejaVu Sans', 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), constrained_layout=True)
for ax, (title, fz, d, pat, ylab) in zip(axs, panels):
    day = days(fz)
    for key, lab, col in ARMS:
        src = d / pat.format('supervised' if key == 'frozen' else key)
        if not src.exists():
            continue
        pts = load(src, day)
        ys = [f if key == 'frozen' else a for _, a, f in pts]
        ax.plot([x for x, _, _ in pts], ys, '-o', ms=3.2, lw=1.6, color=col, mec=SURF, mew=0.6, label=lab,
                zorder=2 if key == 'frozen' else 3)
    ax.set_title(title, loc='left', color=INK, fontsize=9)
    ax.set_xlabel('Days since the first session'); ax.set_ylabel(ylab)
    ax.set_ylim(0, 0.9); ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
axs[1].text(0.98, 0.04, 'gated arm kept no update:\nidentical to frozen', transform=axs[1].transAxes, ha='right', va='bottom',
            color=INK2, fontsize=7)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='outside lower center', ncol=5, frameon=False, fontsize=7.5)
out = ROOT / 'figures'
out.mkdir(exist_ok=True)
for ext in ('png', 'pdf'):
    fig.savefig(out / f'fig2_arms.{ext}', dpi=220, facecolor=SURF)
print('wrote', out / 'fig2_arms.png')
