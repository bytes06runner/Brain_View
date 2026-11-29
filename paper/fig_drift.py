"""Figure 1: a frozen T15 speech decoder degrades with time, and in-distribution confidence calibration stops holding.

Reads paper/chrono_frozen.csv (per-sentence results of the frozen chronological decoder, E9) and recomputes the
entropy threshold tau exactly as selfcal.calibrate_tau does (largest mean_entropy_emit whose admitted
calibration-period sentences have pooled PER <= alpha). Writes paper/figures/fig1_drift.{png,pdf}.
Usage: .venv/bin/python -I paper/fig_drift.py
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
ALPHA = 0.10
C_CAL, C_DEP = '#2a78d6', '#eb6834'        # validated categorical slots 1-2 (dataviz reference palette)
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'

rows = list(csv.DictReader(open(ROOT / 'chrono_frozen.csv')))
for r in rows:
    r['day'], r['edits'], r['n_ref'] = int(r['day']), int(r['edits']), int(r['n_ref'])
    r['ent'] = float(r['mean_entropy_emit'])

cal = sorted((r for r in rows if r['period'] == 'calibration'), key=lambda r: r['ent'])
cum = np.cumsum([r['edits'] for r in cal]) / np.cumsum([r['n_ref'] for r in cal])
ok = np.flatnonzero(cum <= ALPHA)
tau = cal[ok[-1]]['ent']

by = defaultdict(list)
for r in rows:
    by[(r['session'], r['day'], r['period'])].append(r)
S = []
for (s, d, p), rs in sorted(by.items(), key=lambda kv: kv[0][1]):
    adm = [r for r in rs if r['ent'] <= tau]
    S.append(dict(day=d, period=p, per=sum(r['edits'] for r in rs) / sum(r['n_ref'] for r in rs),
                  adm_per=(sum(r['edits'] for r in adm) / sum(r['n_ref'] for r in adm)) if adm else np.nan,
                  cover=len(adm) / len(rs)))


def pooled(sel):
    return sum(r['edits'] for r in sel) / sum(r['n_ref'] for r in sel)


tot = {p: pooled([r for r in rows if r['period'] == p]) for p in ('calibration', 'deployment')}
adm_tot = {p: pooled([r for r in rows if r['period'] == p and r['ent'] <= tau]) for p in tot}
cov_tot = {p: np.mean([r['ent'] <= tau for r in rows if r['period'] == p]) for p in tot}

plt.rcParams.update({'font.size': 8.5, 'font.family': 'DejaVu Sans', 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), constrained_layout=True)
cal_end = max(x['day'] for x in S if x['period'] == 'calibration')

for a in ax:
    a.axvspan(-5, cal_end + 2, color='#f0efec', zorder=0, lw=0)
    a.grid(axis='y', color=GRID, lw=0.6)
    a.set_axisbelow(True)
    a.set_xlim(-5, 625)
    a.set_ylim(0, 0.9)
    a.set_xlabel('Days since first session')
    a.text(0, 0.86, 'calibration', ha='left', va='top', color=INK2, fontsize=7.5)

for p, c, lab in (('calibration', C_CAL, 'Calibration sessions (trained on)'),
                  ('deployment', C_DEP, 'Deployment sessions (never seen)')):
    xs = [x for x in S if x['period'] == p]
    ax[0].plot([x['day'] for x in xs], [x['per'] for x in xs], 'o', ms=4.5, color=c, mec='#fcfcfb', mew=0.8, label=lab)
ax[0].set_ylabel('Phoneme error rate (frozen decoder)')
ax[0].set_title('a   Accuracy decays with time', loc='left', color=INK, fontsize=9)
ax[0].legend(frameon=False, loc='lower right', fontsize=7.5)
ax[0].annotate(f"{tot['calibration']:.1%}", (cal_end, tot['calibration']), xytext=(cal_end + 25, 0.04), color=INK2,
               fontsize=7.5)
ax[0].annotate(f"deployment pooled {tot['deployment']:.1%}", (400, 0.575), xytext=(300, 0.36), color=INK2, fontsize=7.5)

dep = [x for x in S if x['period'] == 'deployment' and not np.isnan(x['adm_per'])]
calS = [x for x in S if x['period'] == 'calibration' and not np.isnan(x['adm_per'])]
ax[1].axhline(ALPHA, color=INK2, lw=1, ls='--')
ax[1].text(615, ALPHA + 0.015, f'target PER ≤ {ALPHA:.2f}', ha='right', color=INK2, fontsize=7.5)
for xs, c in ((calS, C_CAL), (dep, C_DEP)):
    ax[1].scatter([x['day'] for x in xs], [x['adm_per'] for x in xs], s=[8 + 60 * x['cover'] for x in xs], color=c,
                  edgecolor='#fcfcfb', lw=0.8, zorder=3)
ax[1].set_ylabel('PER of confidence-admitted sentences')
ax[1].set_title('b   Calibrated confidence stops holding', loc='left', color=INK, fontsize=9)
ax[1].text(250, 0.24, f"calibration: admits {cov_tot['calibration']:.0%} at {adm_tot['calibration']:.3f}\n"
                      f"deployment: admits {cov_tot['deployment']:.0%} at {adm_tot['deployment']:.3f}\n"
                      f"(marker area = fraction admitted)", color=INK2, fontsize=7.2)

out = ROOT / 'figures'
out.mkdir(exist_ok=True)
for ext in ('png', 'pdf'):
    fig.savefig(out / f'fig1_drift.{ext}', dpi=220, facecolor='#fcfcfb')
print(f'tau={tau:.4f}', {p: round(v, 4) for p, v in tot.items()}, 'admitted', {p: round(v, 3) for p, v in adm_tot.items()},
      'coverage', {p: round(float(v), 3) for p, v in cov_tot.items()})
