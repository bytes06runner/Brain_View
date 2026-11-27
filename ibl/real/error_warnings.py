"""A training-fixed warning threshold, evaluated only on real validation outcomes."""
from clean import HERE
import json
import pandas as pd
import numpy as np

def assess(folder):
    training=pd.read_csv(folder/'train_oof.csv')
    val=pd.read_csv(folder/'predictions.csv').query("method=='selected'").copy()
    assert set(training.trial).isdisjoint(val.trial)
    risk=lambda p:np.minimum(p,1-p)
    cutoff=float(np.quantile(risk(training.p1),.75))
    val['warning']=risk(val.p1)>=cutoff
    val['error']=(val.p1>=.5)!=val.choice
    w=val.warning; err=val.error
    counts={k:int(v.sum()) for k,v in dict(captured=w&err,missed=~w&err,false_alarm=w&~err,correct_unflagged=~w&~err).items()}
    val.to_csv(folder/'warnings.csv',index=False)
    return dict(session=folder.name,subject=json.loads((folder/'results.json').read_text())['subject'],threshold=cutoff,trials=len(val),**counts)
if __name__=='__main__':
    from replicate import INVENTORY, Path, choose
    # This threshold study enrolled the original three recordings and its replication.
    sessions = sorted(Path(entry[1]).stem for entry in [*sorted(INVENTORY)[:3], choose()])
    records = [assess(HERE / eid) for eid in sessions]
    (HERE/'warnings.json').write_text(json.dumps(records,indent=2))
