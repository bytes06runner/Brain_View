"""Exploratory incremental-information diagnostic with a known task prior."""
import h5py,json
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from scipy.special import logit
from clean import HERE,CACHE,score
def run(p):
    train=pd.read_csv(p.parent/'train_oof.csv')
    val=pd.read_csv(p.parent/'predictions.csv').query("method=='selected'").copy()
    with h5py.File(CACHE/(p.parent.name+'.h5')) as f:
        prior=pd.Series(f['trials/probability_left'][:],index=f['trials/trial_index'][:])
    def design(table):
        return np.column_stack((logit(prior.loc[table.trial].to_numpy()),logit(table.p1.clip(1e-8,1-1e-8))))
    assert set(train.trial).isdisjoint(val.trial)
    x,v=design(train),design(val)
    res={}
    for label,cols in [('prior_alone',[0]),('combined',[0,1])]:
        model=LogisticRegression(C=1,class_weight='balanced').fit(x[:,cols],train.choice)
        prob=model.predict_proba(v[:,cols])[:,1]
        val[label]=prob
        res[label]=score(val.choice,prob)
        res[label]['brier']=float(np.mean((prob-val.choice)**2))
        res[label]['coefficients']=model.coef_.ravel().tolist()
        res[label]['intercept']=model.intercept_.item()
    (p.parent/'combined.json').write_text(json.dumps(res,indent=2))
    val.to_csv(p.parent/'combined_trials.csv',index=False)
if __name__=='__main__':
    for p in HERE.glob('*/results.json'):run(p)
