"""Audit published trial probabilities, totals and error-ranking AUC with pair counts."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
here=Path(__file__).resolve().parent
out=json.loads((here/"pilot_result.json").read_text())
data=pd.read_csv(here/"validation_predictions.csv")
clean=data[data.condition=="clean"].set_index("trial")
assert not set(clean.index)&set(out["train_trial_ids"])
for name,part in data.groupby("condition"):
    p=part.set_index("trial").loc[clean.index]
    assert p.index.is_unique and np.array_equal(p.choice,clean.choice)
    prob=p[["p0","p1"]].to_numpy()
    np.testing.assert_allclose(prob.sum(1),1,atol=1e-6)
    err=prob.argmax(1)!=p.choice.to_numpy()
    score=1-prob.max(1)
    delta=score[err,None]-score[~err][None,:]
    if delta.size:
        auc=(np.sum(delta>0)+.5*np.sum(delta==0))/delta.size
        np.testing.assert_allclose(auc,out[name]["error_auc"])
    assert out[name]["errors"]==sum(err)
    print(name,len(p),"validated trials;",int(err.sum()),"errors")
