"""Post hoc sensitivity check with training-derived alert thresholds on real trials."""
from pathlib import Path
import json
import h5py
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent

def audit(key):
    eid = Path(key).stem
    directory = HERE.parent/'real'/eid
    train = pd.read_csv(directory/'train_oof.csv')
    panel = pd.read_csv(HERE/(eid+'.csv'))
    with h5py.File(HERE.parents[1]/'data/ibl'/Path(key).name) as source:
        odds = pd.Series(np.round(logit(source['trials/probability_left'][:]), 12),
                         index=source['trials/trial_index'][:])
    sign = np.sign(LogisticRegression().fit(odds.loc[train.trial].to_numpy()[:,None],train.choice).coef_.item())
    def design(rows):
        p = rows.p1.to_numpy()
        return np.column_stack([np.minimum(p,1-p), (1-2*(p>=.5))*sign*odds.loc[rows.trial].to_numpy()])
    x, v = design(train), design(panel)
    train_error = (train.p1>=.5)!=train.choice
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1)).fit(x,train_error)
    labels = ['confidence','prior_opposition','augmented']
    training = np.column_stack([x,model.predict_proba(x)[:,1]])
    validation = np.column_stack([v,model.predict_proba(v)[:,1]])
    np.testing.assert_allclose(validation,panel[labels],atol=1e-12,rtol=0)
    err = panel.error.to_numpy(dtype=bool)
    assert not set(train.trial).intersection(panel.trial)
    output = {}
    selections = []
    for j,label in enumerate(labels):
        cut = np.quantile(training[:,j],.75)
        flags = validation[:,j]>=cut
        output[label] = dict(cutoff=float(cut),flagged=int(flags.sum()),caught=int(sum(flags&err)),
                             false_alarms=int(sum(flags&~err)),missed=int(sum(~flags&err)))
        order=np.lexsort((panel.trial,-validation[:,j]))
        selections.append(set(panel.trial.iloc[order[:int(np.ceil(len(panel)/4))]]).intersection(panel.trial[err]))
    return dict(subject=json.loads((directory/'results.json').read_text())['subject'], trials=len(panel),
                errors=int(err.sum()),training_threshold=output,quarter_budget_shared_catches=len(selections[1]&selections[2]),
                only_disagreement=sorted(selections[1]-selections[2]),only_combined=sorted(selections[2]-selections[1]))

if __name__=='__main__':
    results=[audit(key) for _,key,_ in json.loads((HERE/'selected.json').read_text())]
    (HERE/'operating_point.json').write_text(json.dumps(results,indent=2)+'\n')
