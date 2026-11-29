"""Deployment-period evaluation of the chronological T15 decoder (protocol: paper/chrono_protocol.md).

Usage: .venv/bin/python -I paper/chrono_eval.py <checkpoint_dir> [device]
For calibration sessions 1-14 it scores each session's own day map (sanity check against the training log).
For deployment sessions 15-44 it scores the frozen decoder using the last calibration map (session 14), i.e. what a
patient would get with no recalibration after day 65. Only val splits are scored; official test splits are unused.
Writes paper/chrono_frozen.csv (one row per sentence) and prints per-session PER.
"""
import csv, os, sys
from datetime import date
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'paper'))
import model_io, t15

TASK = os.environ.get('TASK', 't15')       # 't15' speech (phonemes) or 'h2' handwriting (characters)
N_CAL = int(os.environ.get('N_CAL', 15))
ALL = t15.sessions()                      # chronological
d0 = date(*map(int, ALL[0].split('.')[1:]))
day = lambda s: (date(*map(int, s.split('.')[1:])) - d0).days

if __name__ == '__main__':
    dec = model_io.Decoder(sys.argv[1], device=sys.argv[2] if len(sys.argv) > 2 else 'cpu')
    assert dec.sessions == ALL[:N_CAL], f'checkpoint must be trained on calibration sessions 0-{N_CAL - 1} only'
    rows = []
    for i, s in enumerate(ALL):
        val = [t for t in t15.load(s, 'val') if 'phonemes' in t]
        if not val:
            continue
        k = i if i < N_CAL else N_CAL - 1
        L = dec.logits([dec.smooth(t['x']) for t in val], dec.W[k], dec.B[k])
        for t, lg in zip(val, L):
            e = t15.edit_distance(t15.greedy(lg), t['phonemes'])
            rows.append(dict(session=s, idx=i, day=day(s), period='calibration' if i < N_CAL else 'deployment',
                             map_used=k, block=t['block'], trial=t['trial'], edits=e, n_ref=len(t['phonemes']), **t15.signals(lg)))
        r = [q for q in rows if q['session'] == s]
        print(i, s, f"day {day(s):3d}", 'own' if i < N_CAL else 'frozen', round(sum(q['edits'] for q in r) / sum(q['n_ref'] for q in r), 4), flush=True)
    with (ROOT / ('paper/chrono_frozen.csv' if TASK == 't15' else f'paper/{TASK}_frozen.csv')).open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for p in ('calibration', 'deployment'):
        r = [q for q in rows if q['period'] == p]
        print(p, 'PER', round(sum(q['edits'] for q in r) / sum(q['n_ref'] for q in r), 4), 'sentences', len(r))
