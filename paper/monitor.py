"""E13: label-free session monitor ("ask for recalibration" trigger), fitted on calibration sessions only.

Per session, the signal is the mean over sentences of mean_entropy_emit (entropy of the decoder's output distribution at
emitted, non-blank frames: the same quantity selfcal.py thresholds). A line PER ~ signal is fitted on calibration
sessions only and applied to deployment sessions. An alarm fires when the predicted PER exceeds THRESH.
Disclosed alternative: frame-averaged entropy (all frames, blanks included) is a much weaker monitor (rho ~0.5 on T15).
Usage: .venv/bin/python -I paper/monitor.py [frozen_csv] [THRESH]   (default paper/chrono_frozen.csv, 0.2)
Writes <frozen_csv stem>_monitor.csv next to the input.
"""
import csv, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / 'chrono_frozen.csv'
THRESH = float(sys.argv[2]) if len(sys.argv) > 2 else 0.2
g = defaultdict(list)
for r in csv.DictReader(open(src)):
    g[(r['session'], int(r['day']), r['period'])].append(r)
S = [dict(session=s, day=d, period=p, signal=float(np.mean([float(r['mean_entropy_emit']) for r in rs])),
          per=sum(int(r['edits']) for r in rs) / sum(int(r['n_ref']) for r in rs)) for (s, d, p), rs in sorted(g.items(), key=lambda k: k[0][1])]
cal = [x for x in S if x['period'] == 'calibration']
dep = [x for x in S if x['period'] == 'deployment']
a, b = np.polyfit([x['signal'] for x in cal], [x['per'] for x in cal], 1)
for x in S:
    x['pred'] = a * x['signal'] + b
    x['alarm'] = int(x['pred'] > THRESH)
bad = np.array([x['per'] > THRESH for x in dep]); al = np.array([x['alarm'] for x in dep], bool)
print(f'fit on {len(cal)} calibration sessions: PER = {a:.3f} * entropy + {b:.3f}')
print(f'deployment sessions {len(dep)}: Spearman(signal, PER) = {spearmanr([x["signal"] for x in dep], [x["per"] for x in dep])[0]:.2f}')
print(f'alarm (pred PER > {THRESH}): catches {int((al & bad).sum())}/{int(bad.sum())} bad sessions, '
      f'{int((al & ~bad).sum())} false alarms; first alarm on day {min([x["day"] for x in dep if x["alarm"]], default=None)}')
print(f'magnitude: predicted mean {np.mean([x["pred"] for x in dep]):.2f} vs true {np.mean([x["per"] for x in dep]):.2f}')
out = src.with_name(src.stem + '_monitor.csv')
with out.open('w') as f:
    w = csv.DictWriter(f, fieldnames=list(S[0])); w.writeheader()
    for x in S:
        w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in x.items()})
