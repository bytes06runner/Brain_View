"""Observed choice-prior baseline and descriptive risk/coverage on unchanged neural trials."""
from pathlib import Path
import json
import h5py,numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from clean import CACHE,HERE,score
def run(p):
    row=json.loads(p.read_text())
    pred=pd.read_csv(p.parent/'predictions.csv').query("method=='selected'").copy()
    with h5py.File(CACHE/(row['session']+'.h5')) as f:
        t=f['task_aligned_intervals/choice']
        dom=f['ts1_train_domain'];l,r=t['start'][:],t['end'][:]
        ix=np.flatnonzero(((l[:,None]>=dom['start'][:])&(r[:,None]<=dom['end'][:])).any(1))
        ix=ix[np.isin(t['choice'][ix],[0,1])]
        prior=pd.Series(f['trials/probability_left'][:],index=f['trials/trial_index'][:])
        assert prior.index.is_unique and set(t['trial_index'][ix]).isdisjoint(pred.trial)
        mod=LogisticRegression(class_weight='balanced').fit(prior.loc[t['trial_index'][ix]].to_numpy()[:,None],t['choice'][ix])
        pp=mod.predict_proba(prior.loc[pred.trial].to_numpy()[:,None])[:,1]
    pred['prior_only_p1']=pp
    pred['confidence']=np.maximum(pred.p1,1-pred.p1)
    pred['error']=((pred.p1>=.5)!=pred.choice).astype(int)
    pred=pred.sort_values(['confidence','trial'],ascending=[False,True])
    rc=[]
    for frac in (.5,.75,1.):
        v=pred.iloc[:int(np.ceil(len(pred)*frac))]
        rc.append(dict(trials=len(v),coverage=len(v)/len(pred),errors=int(v.error.sum()),error_fraction=float(v.error.mean())))
    pred.to_csv(p.parent/'control_trials.csv',index=False)
    (p.parent/'controls.json').write_text(json.dumps(dict(task_prior=score(pd.read_csv(p.parent/'predictions.csv').query("method=='selected'").choice,pp),risk_coverage=rc),indent=2))
if __name__=='__main__':
    for p in HERE.glob('*/results.json'):run(p)
