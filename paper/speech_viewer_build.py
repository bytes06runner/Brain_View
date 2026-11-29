"""Package the speech-BCI results for the offline viewer (ibl/viewer/speech.html).

Inputs are committed per-sentence/per-session results only (T15 is CC0; no neural samples are included):
paper/chrono_frozen.csv, paper/chrono_frozen_monitor.csv and <results_dir>/selfcal_*.csv + arms_summary.csv.
Usage: .venv/bin/python -I paper/speech_viewer_build.py [results_dir]   (default paper/results/t15_arms_v4_A2)
Writes ibl/viewer/speech-data.js.
"""
import csv, json, subprocess, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'paper/results/t15_arms_v4_A2'
ALPHA = 0.10

rows = list(csv.DictReader(open(ROOT / 'paper/chrono_frozen.csv')))
for r in rows:
    r['edits'], r['n_ref'], r['ent'] = int(r['edits']), int(r['n_ref']), float(r['mean_entropy_emit'])
cal = sorted((r for r in rows if r['period'] == 'calibration'), key=lambda r: r['ent'])
cum = np.cumsum([r['edits'] for r in cal]) / np.cumsum([r['n_ref'] for r in cal])
tau = cal[np.flatnonzero(cum <= ALPHA)[-1]]['ent']

mon = {r['session']: r for r in csv.DictReader(open(ROOT / 'paper/chrono_frozen_monitor.csv'))}
by = defaultdict(list)
for r in rows:
    by[r['session']].append(r)
sessions = []
for s, rs in sorted(by.items(), key=lambda kv: int(kv[1][0]['day'])):
    adm = [r for r in rs if r['ent'] <= tau]
    sessions.append(dict(session=s, idx=int(rs[0]['idx']), day=int(rs[0]['day']), period=rs[0]['period'], n=len(rs),
                         per=round(sum(r['edits'] for r in rs) / sum(r['n_ref'] for r in rs), 4),
                         adm_per=round(sum(r['edits'] for r in adm) / sum(r['n_ref'] for r in adm), 4) if adm else None,
                         cover=round(len(adm) / len(rs), 3), pred=float(mon[s]['pred']), alarm=int(mon[s]['alarm'])))


def pooled(sel):
    return sum(r['edits'] for r in sel) / sum(r['n_ref'] for r in sel)


arms = {}
for p in sorted(RES.glob('selfcal_*.csv')):
    arm = p.stem.removeprefix('selfcal_')
    if '_tune' in arm:
        continue
    arms[arm] = [dict(session=r['session'], idx=int(r['idx']), per=float(r['per_after']), accepted=int(r['accepted']),
                      n_adm=int(r['n_admitted']), adm_per=None if r['admitted_true_per'] in ('', 'nan') else float(r['admitted_true_per']),
                      asked=int(r.get('asked') or 0)) for r in csv.DictReader(open(p))]
SUMF = next((RES / f for f in ('arms_summary_skip3.csv', 'arms_summary.csv') if (RES / f).exists()), None)   # A2 headline first
summary = list(csv.DictReader(open(SUMF))) if SUMF else []
dep = [r for r in rows if r['period'] == 'deployment']
devr = [x for x in sessions if x['period'] == 'deployment']
bad = [x for x in devr if x['per'] > 0.2]
commit = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
data = dict(
    meta=dict(tau=round(tau, 4), alpha=ALPHA, results=str(RES.relative_to(ROOT)), summary_file=SUMF.name if SUMF else None, commit=commit,
              n_sentences=len(rows), n_sessions=len(sessions), last_day=max(x['day'] for x in sessions)),
    headline=dict(per_cal=round(pooled([r for r in rows if r['period'] == 'calibration']), 4), per_dep=round(pooled(dep), 4),
                  adm_cal=round(pooled([r for r in cal if r['ent'] <= tau]), 4), adm_dep=round(pooled([r for r in dep if r['ent'] <= tau]), 4),
                  cov_cal=round(float(np.mean([r['ent'] <= tau for r in cal])), 3), cov_dep=round(float(np.mean([r['ent'] <= tau for r in dep])), 3),
                  alarm_hits=sum(x['alarm'] for x in bad), alarm_bad=len(bad),
                  alarm_false=sum(x['alarm'] for x in devr if x['per'] <= 0.2)),
    sessions=sessions, arms=arms, summary=summary)
out = ROOT / 'ibl/viewer/speech-data.js'
out.write_text('window.SPEECH = ' + json.dumps(data, separators=(',', ':')) + ';\n')
print('wrote', out, out.stat().st_size // 1024, 'KB;', 'arms', list(arms), 'headline', data['headline'])
