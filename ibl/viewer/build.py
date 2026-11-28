"""Package the audited results as a self-contained, read-only offline viewer."""
from pathlib import Path
import json,sys
import numpy as np,pandas as pd,h5py
DIR=Path(__file__).resolve().parent
REAL=DIR.parent/'real'
CACHE=DIR.parents[1]/'data/ibl'
sys.path.insert(0,str(REAL))
from replicate import choose
def load_session(w):
    eid=w['session'];folder=REAL/eid
    pred=pd.read_csv(folder/'warnings.csv')
    results=json.loads((folder/'results.json').read_text())
    trials=[]
    with h5py.File(CACHE/(eid+'.h5')) as f:
        ids=f['units/id'].asstr()[:]
        order=np.linspace(0,len(ids)-1,min(32,len(ids)),dtype=int)
        remap=np.full(len(ids),-1);remap[order]=np.arange(len(order))
        ts=f['spikes/timestamps'][:];unit=f['spikes/unit_index'][:]
        for row in pred.itertuples():
            a,b=np.searchsorted(ts,[row.start,row.movement_onset]); ticks=remap[unit[a:b]]
            keep=ticks>=0
            spikes=np.column_stack((np.round((ts[a:b][keep]-row.movement_onset)*1000,2),ticks[keep])).tolist()
            trials.append(dict(id=int(row.trial),onset=row.movement_onset,p=row.p1,choice=row.choice,warning=bool(row.warning),error=bool(row.error),spikes=spikes))
    return dict(**w,replication=eid==Path(choose()[1]).stem,units=results['units'],bacc=results['metrics']['selected']['bacc'],feature=results['chosen'][3],ids=ids[order].tolist(),rows=trials)
def build():
    sessions=[load_session(x) for x in json.loads((REAL/'warnings.json').read_text())]
    sources=json.loads((REAL/'candidate_probes.json').read_text())
    incidents=[]
    for probe in sources['flagged']:
        pid=probe['probe']
        one=json.loads((REAL/(pid+'-val-window.json')).read_text())
        voltage=json.loads((REAL/(pid+'-val-voltage.json')).read_text())
        incidents.append(dict(subject=probe['subject'],session=probe['session'],probe=pid,**one,voltage=voltage['records'],source=voltage['key'],etag=voltage['etag']))
    data=json.dumps(dict(sessions=sessions,incidents=incidents),separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    page=(DIR/'template.html').read_text().replace('/*DATA*/null',data)
    (DIR/'analysis.html').write_text(page)
    probes=json.loads((REAL/'trial_voltage.json').read_text())
    traces=[dict(subject=p['subject'],session=p['session'],probe=p['probe'],rate=p['sample_rate_hz'],
                 trial=t['trial'],movement=t['movement_onset_s'],**t['trace'])
            for p in probes for t in p['trials']]
    (DIR/'voltage-data.js').write_text('const VOLTAGE='+json.dumps(traces,separators=(',',':'))+';')
if __name__=='__main__':build()
