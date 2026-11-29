"""Summarise the self-calibration arms against the frozen and fully supervised references.

Reads <dir>/[prefix]selfcal_<arm>.csv (written by selfcal.py) and the frozen per-sentence file, which supplies each
session's reference length so session PERs can be pooled by phonemes. Reports, per arm: pooled deployment PER, the
fraction of the frozen->supervised gap recovered, sessions where the arm is worse than frozen by > HARM (the
protocol's do-no-harm margin), the worst such session, gate acceptance and the true PER of admitted pseudo-labels.
Also checks that every arm's per_frozen column reproduces the frozen file (same model, same sessions).
Usage: .venv/bin/python -I paper/analyse_arms.py <dir> [frozen_csv] [prefix] [tag]
Set SKIP=3 to drop the first three deployment sessions (amendment A2: they were used to tune the update recipe).
Writes <dir>/arms_summary[tag][_skipN].csv.
"""
import csv, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

D = Path(sys.argv[1])
FROZEN = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent / 'chrono_frozen.csv'
PREFIX = sys.argv[3] if len(sys.argv) > 3 else ''
TAG = sys.argv[4] if len(sys.argv) > 4 else ''
ARMS = ['naive', 'selfcal', 'selflex', 'ask20', 'sup20', 'supervised']
ARMS += sorted({p.stem[len(PREFIX) + 8:-len(TAG) or None] for p in D.glob(f'{PREFIX}selfcal_bud*{TAG}.csv')},
               key=lambda a: tuple(int(v) for v in a[3:].split('_every')))       # label-budget arms (A3)
import os
SKIP = int(os.environ.get('SKIP', 0))
N_CAL = int(os.environ.get('N_CAL', 15))       # 10 for H2
HARM = 0.02
BANDS = [(0, 100), (100, 200), (200, 400), (400, 10_000)]

edits, nref, day = defaultdict(int), defaultdict(int), {}
for r in csv.DictReader(open(FROZEN)):
    if r['period'] == 'deployment' and int(r['idx']) >= N_CAL + SKIP:
        edits[r['session']] += int(r['edits']); nref[r['session']] += int(r['n_ref']); day[r['session']] = int(r['day'])
frozen = {s: edits[s] / nref[s] for s in nref}

runs = {}
for arm in ARMS:
    p = D / f'{PREFIX}selfcal_{arm}{TAG}.csv'
    if p.exists() and p.stat().st_size:
        rows = list(csv.DictReader(open(p)))
        if rows:
            runs[arm] = {r['session']: r for r in rows}


def pooled(vals):
    ss = [s for s in vals if s in nref]
    return sum(vals[s] * nref[s] for s in ss) / sum(nref[s] for s in ss)


sup = {s: float(r['per_after']) for s, r in runs.get('supervised', {}).items()}
summary = []
for arm, R in runs.items():
    ss = [s for s in R if s in nref]
    after = {s: float(R[s]['per_after']) for s in ss}
    pf = {s: float(R[s]['per_frozen']) for s in ss}
    mism = max(abs(pf[s] - frozen[s]) for s in ss)
    delta = {s: after[s] - frozen[s] for s in ss}
    harmed = [s for s in ss if delta[s] > HARM]
    worst = max(ss, key=lambda s: delta[s])
    f_p, a_p = pooled({s: frozen[s] for s in ss}), pooled(after)
    common = [s for s in ss if s in sup]
    gap = (pooled({s: frozen[s] for s in common}) - pooled({s: after[s] for s in common})) / \
          (pooled({s: frozen[s] for s in common}) - pooled({s: sup[s] for s in common})) if common and arm != 'supervised' else float('nan')
    adm = [float(R[s]['admitted_true_per']) for s in ss if R[s]['admitted_true_per'] not in ('', 'nan')]
    row = dict(arm=arm, sessions=len(ss), frozen_check_maxdiff=round(mism, 4), per_frozen=round(f_p, 4), per_arm=round(a_p, 4),
               gap_recovered=round(gap, 3), harmed=len(harmed), worst_session=worst, worst_delta=round(delta[worst], 4),
               accepted=sum(int(R[s]['accepted']) for s in ss), asked=sum(int(R[s].get('asked') or 0) for s in ss),
               admitted_pl_per=round(float(np.mean(adm)), 4) if adm else '')
    for lo, hi in BANDS:
        b = [s for s in ss if lo <= day[s] < hi]
        row[f'per_d{lo}_{hi}'] = round(pooled({s: after[s] for s in b}), 4) if b else ''
    summary.append(row)

if summary:
    keys = list(summary[0])
    print(' | '.join(keys))
    for r in summary:
        print(' | '.join(str(r[k]) for k in keys))
    band_frozen = {f'per_d{lo}_{hi}': round(pooled({s: frozen[s] for s in nref if lo <= day[s] < hi}), 4)
                   for lo, hi in BANDS if any(lo <= day[s] < hi for s in nref)}
    print('frozen by band:', band_frozen)
    with (D / f"arms_summary{TAG}{f'_skip{SKIP}' if SKIP else ''}.csv").open('w') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(summary)
else:
    print('no arm results found in', D)
