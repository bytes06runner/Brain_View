"""Package trust-study outputs for the offline viewer (ibl/viewer/trust-data.js). Reads only saved results."""
import csv, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
T = ROOT / 'trust'
res = json.loads((T / 'results.json').read_text())
dev = json.loads((T / 'development.json').read_text())
viz = json.loads((T / 'viz.json').read_text())
F = res['frozen']
num = lambda v: round(float(v), 4)
blocks = []
for r in csv.DictReader((T / 'blocks.csv').open()):
    blocks.append({k: (r[k] if k in ('dataset', 'day', 'block') else num(r[k])) for k in
                   ('dataset', 'day', 'block', 'days_elapsed', 'dropped', 'r2_frozen', 'r2_deployed', 'r2_renorm_only',
                    'r2_random_mean', 'r2_random_p05', 'r2_random_p95', 'rate_shift', 'predicted_r2_rate_shift')})
devpts = [dict(k=r['k'], rate_shift=num(r['rate_shift']), r2=num(r[F['deployed']])) for r in dev['h1']['dev_rows']]
prereg = [(T / 'preregistration.sha256').read_text().split('\n')[0] + ', amendment 1 ' +
          (T / 'preregistration_amendment1.sha256').read_text().split('\n')[0]]
data = dict(results=res['results'], frozen=dict(primary=F['primary_score'], tau=F['triage_tau'], alpha=F['alpha'],
                                                map=F['h1_map'], dev_rho=F['dev_spearman_deployed']),
            blocks=blocks, dev=devpts, traces={ds: viz[ds]['traces'] for ds in viz},
            channel_z={ds: viz[ds]['channel_z'] for ds in viz}, prereg_time=prereg[0],
            sources=dict(h1=json.loads((T / 'manifest_h1.json').read_text())['dandiset'],
                         m1=json.loads((T / 'manifest_m1.json').read_text())['dandiset']))
(ROOT / 'ibl/viewer/trust-data.js').write_text('window.TRUST=' + json.dumps(data, separators=(',', ':')) + ';\n')
print('wrote', len(blocks), 'blocks', len(devpts), 'dev points')
