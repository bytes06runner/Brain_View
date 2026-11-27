"""Reproduce selected-model trial probabilities by independent histogramming and matrix scoring."""
import json
from pathlib import Path
import h5py,numpy as np,pandas as pd
from scipy.special import expit
from clean import CACHE,HERE
def verify(p):
    record=json.loads(p.read_text()); d=p.parent
    rows=pd.read_csv(d/'predictions.csv').query("method=='selected'")
    weights=np.load(d/'selected.npz')
    with h5py.File(CACHE/(d.name+'.h5')) as f:
        times=f['spikes/timestamps'][:]; units=f['spikes/unit_index'][:]
        count=len(f['units/id']);width=weights['coef'].shape[1]
        flavor=record['chosen'][3]
        output=[]
        for row in rows.itertuples():
            lo,hi=row.start,row.movement_onset
            if flavor=='last_100ms':lo+=.9*(hi-lo)
            a,b=np.searchsorted(times,[lo,hi])
            bins=width//count
            pos=np.minimum(((times[a:b]-lo)/(hi-lo)*bins).astype(int),bins-1)
            x=np.bincount(pos*count+units[a:b],minlength=width)
            output.append(expit(((x-weights['mean'])/weights['scale'])@weights['coef'][0]+weights['intercept'][0]))
    delta=float(np.max(np.abs(rows.p1-output)))
    assert delta<1e-6,(d.name,delta)
    wrong=(np.array(output)>=.5)!=rows.choice
    right_by_class=(~wrong).groupby(rows.choice).mean()
    assert abs(right_by_class.mean()-record['metrics']['selected']['bacc'])<1e-10
    print(d.name,len(rows),'real validation trials independently rescored; maximum probability difference',delta)
if __name__=='__main__':
    for p in sorted(HERE.glob('*/results.json')):verify(p)
