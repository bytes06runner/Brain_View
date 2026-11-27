"""Post-pilot diagnostic: can a simple training-only readout decode clean choices?"""
import json,h5py,numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from pilot import make_data,evaluate,CACHE,KEY,HERE,Path

def main():
    with h5py.File(CACHE/Path(KEY).name) as f: data=make_data(f)
    x,y,_=data["train"]
    v,target,_=data["val"]
    model=make_pipeline(StandardScaler(),LogisticRegression(C=.01,max_iter=2000))
    model.fit(x.sum(1).numpy(),y.numpy())
    result={}
    masks=json.loads((HERE/"session_audit.json").read_text())["unit_indices"]
    for name,mask in {"clean":[],**masks}.items():
        counts=v.sum(1).numpy()
        counts[:,mask]=0
        p=model.predict_proba(counts)
        result[name]=evaluate(target.numpy(),p)
    print(result)
    (HERE/"linear_diagnostic.json").write_text(json.dumps(result,indent=2))
if __name__=="__main__":main()
