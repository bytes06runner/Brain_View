"""Reconstruct the additional animal's cross-validation and warning score from source events."""
import hashlib
import json
from pathlib import Path
import sys
import h5py
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

root=Path(sys.argv[1]).resolve()
real=root/'ibl/real'
data=root/'data/ibl'
manifest=pd.read_csv(data/'upstream/ibl_brain_wide_bench_2026/data/bwm_qc.csv')
subjects=manifest.groupby('eid').subject_id.unique()
assert all(len(s)==1 for s in subjects)
inv=sorted(json.loads((root/'ibl/eval_inventory.json').read_text()))
excluded={subjects[Path(k).stem][0] for _,k,_ in inv[:3]}
excluded|={p['subject'] for p in json.loads((real/'candidate_probes.json').read_text())['flagged']}
size,key,etag=next(row for row in inv if subjects[Path(row[1]).stem][0] not in excluded)
sid=Path(key).stem
path=data/(sid+'.h5')
assert path.stat().st_size==size
with path.open('rb') as stream:
    hashes=[]
    while chunk:=stream.read(8*1024*1024):
        hashes.append(hashlib.md5(chunk).digest())
assert etag.strip('"')==hashlib.md5(b''.join(hashes)).hexdigest()+'-'+str(len(hashes))

with h5py.File(path) as f:
    a=f['task_aligned_intervals/choice']
    tr=a['trial_index'][:];left=a['start'][:];right=a['end'][:]
    times=f['spikes/timestamps'][:];units=f['spikes/unit_index'][:];n=len(f['units/id'])
    def rows(name):
        g=f['ts1_'+name+'_domain']
        use=set()
        for l,r in zip(g['start'][:],g['end'][:]):
            use.update(np.flatnonzero((l<=left)&(right<=r)))
        return sorted(use)
    train=rows('train');validation=rows('val')
    assert set(train).isdisjoint(validation)
    assert f['subject'].attrs['id']==subjects[sid][0]
    # Remove only published nonbinary codes. No test choices are read.
    train=np.array(train)[np.isin(a['choice'][train],[0,1])]
    validation=np.array(validation)[np.isin(a['choice'][validation],[0,1])]
    y=a['choice'][train];v=a['choice'][validation]
    xx=[]
    for i in np.r_[train,validation]:
        p,q=np.searchsorted(times,[left[i],right[i]])
        # A single 2-D histogram per trial independently processes all 10 bins and units.
        bucket=np.searchsorted(np.linspace(left[i],right[i],11),times[p:q],side='right')-1
        xx.append(np.bincount(bucket*n+units[p:q],minlength=10*n).reshape(10,n))
    x=np.array(xx,dtype=np.float32)
nt=len(train)
def balanced(y,p):
    pred=p>=.5
    return np.mean([np.mean(pred[y==k]==k) for k in [0,1]])
def model(x,ids,c):
    scale=StandardScaler()
    z=scale.fit_transform(x[ids])
    lr=LogisticRegression(C=c,solver='liblinear',class_weight='balanced',max_iter=2000,random_state=0)
    lr.fit(z,y[ids]);return lambda v:lr.predict_proba(scale.transform(v))[:,1]
options=[]; max_prob=-1; winner=None
for label,features in [('one_second',x.sum(1)),('last_100ms',x[:,9]),('ten_bins',x.reshape(len(x),10*n))]:
    for c in [.001,.01,.1]:
        p=np.empty(nt)
        for test in np.array_split(np.argsort(left[train]),3):
            fit=np.flatnonzero((right[train]+20<min(left[train][test]))|(left[train]-20>max(right[train][test])))
            assert set(test).isdisjoint(fit)
            p[test]=model(features,fit,c)(features[test])
        val=balanced(y,p); options.append(val)
        if val>max_prob:
            max_prob=val; winner=(label,c,p.copy(),features)
label,c,p,features=winner
pred=model(features,np.arange(nt),c)(features[nt:])
truth=pd.read_csv(real/sid/'predictions.csv').query("method=='selected'")
assert tr[validation].tolist()==truth.trial.tolist()
threshold=np.quantile(np.minimum(p,1-p),.75)
warnings=np.minimum(pred,1-pred)>=threshold;error=(pred>=.5)!=v
counts=[int(np.sum(a)) for a in [error&warnings,error&~warnings,~error&warnings,~error&~warnings]]
reports=json.loads((real/sid/'results.json').read_text())
assert np.allclose([opt[0] for opt in reports['cv']],options)
assert reports['chosen'][3]==label and reports['chosen'][2]==c
np.testing.assert_allclose(pred,truth.p1,atol=1e-7)
np.testing.assert_allclose(p,pd.read_csv(real/sid/'train_oof.csv').p1,atol=1e-7)
report=next(i for i in json.loads((real/'warnings.json').read_text()) if i['session']==sid)
assert counts==[report[k] for k in ['captured','missed','false_alarm','correct_unflagged']]
np.testing.assert_allclose(threshold,report['threshold'])
print(f"{sid} {nt} train {len(v)} validation; {label}, C={c}; CV balanced accuracy {max_prob:.8f}, validation {balanced(v,pred):.8f}")
print(f"Max probability discrepancy {np.abs(pred-truth.p1).max():.3g}; cutoff {threshold:.12f}; counts {counts}")

# Independently fit the task-prior control and the two-feature choice predictor.
from scipy.special import logit
with h5py.File(path) as f:
    prior = dict(zip(f['trials/trial_index'][:], f['trials/probability_left'][:]))
block_train = np.array([prior[k] for k in tr[train]])
block_val = np.array([prior[k] for k in tr[validation]])
design_train = np.stack([logit(block_train), logit(np.clip(p,1e-8,1-1e-8))], axis=1)
design_val = np.stack([logit(block_val), logit(np.clip(pred,1e-8,1-1e-8))], axis=1)
combined = pd.read_csv(real/sid/'combined_trials.csv')
for name, cols in [('prior_alone',[0]), ('combined',[0,1])]:
    lr = LogisticRegression(class_weight='balanced').fit(design_train[:,cols], y)
    probabilities = lr.predict_proba(design_val[:,cols])[:,1]
    np.testing.assert_allclose(combined[name], probabilities, atol=1e-7, rtol=0)
    print(f"{name} balanced accuracy {balanced(v,probabilities):.8f}")
bands = np.quantile(np.minimum(p,1-p), [.25,.5,.75])
observed = pd.read_csv(real/'warning_calibration.csv').query('session==@sid')
risk = np.minimum(pred,1-pred)
for row in observed.itertuples():
    subset = np.digitize(risk,bands) == row.band-1
    assert subset.sum()==row.trials and error[subset].sum()==row.errors
    np.testing.assert_allclose(risk[subset].mean(),row.mean_predicted_error)
    np.testing.assert_allclose(error[subset].mean(),row.observed_error)
    np.testing.assert_allclose(((risk[subset]-error[subset])**2).mean(),row.mean_squared_probability_error)
print('Validated all four calibration bands.')
