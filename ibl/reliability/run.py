from pathlib import Path
import sys,json
import numpy as np,pandas as pd,h5py
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'real'),str(HERE.parent)]
from clean import CACHE,INVENTORY,run
from fetch import session_file

def select():
    real=HERE.parent/'real'
    used={s['subject'] for s in json.loads((real/'warnings.json').read_text())}
    used.update(r['subject'] for r in json.loads((real/'candidate_probes.json').read_text())['flagged'])
    qc=pd.read_csv(CACHE/'upstream/ibl_brain_wide_bench_2026/data/bwm_qc.csv').drop_duplicates('eid').set_index('eid')
    result=[]
    for entry in sorted(INVENTORY):
        eid=Path(entry[1]).stem;subject=qc.loc[eid,'subject_id']
        if subject not in used:
            result.append(entry);used.add(subject)
        if len(result)==2:break
    return result

def evaluate(e):
    eid=Path(e[1]).stem;d=HERE.parent/'real'/eid
    with h5py.File(CACHE/Path(e[1]).name) as f:
        prior=pd.Series(f['trials/probability_left'][:],index=f['trials/trial_index'][:])
    tr=pd.read_csv(d/'train_oof.csv');v=pd.read_csv(d/'predictions.csv').query("method=='selected'").copy()
    orient=LogisticRegression().fit(logit(prior.loc[tr.trial].to_numpy())[:,None],tr.choice).coef_.item()
    def features(df):
        pred=(df.p1>=.5).astype(int)
        # Complementary block probabilities have equal log-odds magnitude.
        # Remove round-off so ties resolve by the prespecified trial ID.
        log_odds=np.round(logit(prior.loc[df.trial].to_numpy()),12)
        return np.column_stack([np.minimum(df.p1,1-df.p1),(1-2*pred)*np.sign(orient)*log_odds]),(pred!=df.choice).to_numpy()
    x,y=features(tr);z,err=features(v);model=make_pipeline(StandardScaler(),LogisticRegression(C=1)).fit(x,y)
    results={};v['error']=err
    for label,score in [('confidence',z[:,0]),('prior_opposition',z[:,1]),('augmented',model.predict_proba(z)[:,1])]:
        n=int(np.ceil(len(err)/4));top=np.lexsort((v.trial,-score))[:n]
        results[label]=dict(auc=float(roc_auc_score(err,score)),flagged=n,caught=int(err[top].sum()),errors=int(err.sum()),trials=len(err))
        v[label]=score
    v.to_csv(HERE/(eid+'.csv'),index=False)
    (HERE/(eid+'.json')).write_text(json.dumps(dict(subject=json.loads((d/'results.json').read_text())['subject'],session=eid,results=results),indent=2))
if __name__=='__main__':
    manifest=HERE/'selected.json'
    if not manifest.exists():manifest.write_text(json.dumps(select(),indent=2))
    for entry in json.loads(manifest.read_text()):
        p=CACHE/Path(entry[1]).name
        if not p.exists():session_file(*entry)
        run(entry);evaluate(entry)
