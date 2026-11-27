"""Post-hoc calibration using previously unused official training trials."""
import csv,json
import h5py
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from pilot import CACHE,KEY,Path,HERE,SEED,Decoder,evaluate,in_split
from fetch import verify_model

def main():
    verify_model()
    result=json.loads((HERE/"pilot_result.json").read_text())
    rng=np.random.default_rng(SEED)
    with h5py.File(CACHE/Path(KEY).name) as f:
        t=f["task_aligned_intervals/choice"]
        left,right=t["start"][:],t["end"][:]
        rows=np.flatnonzero(in_split(left,right,f["ts1_train_domain"]))
        rows=rows[np.isin(t["choice"][rows],[0,1])]
        train_ids=t["trial_index"][rows]
        rows=rows[~np.isin(train_ids,result["train_trial_ids"])]
        cal_ids=t["trial_index"][rows]
        cal_y=t["choice"][rows]
        times=f["spikes/timestamps"][:];units=f["spikes/unit_index"][:]
        n=len(f["units/id"])
        model=Decoder(n,torch.load(CACHE/"ndt_stitch.pt",map_location="cpu",weights_only=False,mmap=True)["model_state_dict"])
        missing,extra=model.load_state_dict(torch.load(CACHE/"pilot-adapter.pt",weights_only=True),strict=False)
        assert not extra and all(k.startswith("encoder.") or k=="position" for k in missing)
        model.eval()
        margins=[]
        with torch.inference_mode():
            for batch in np.array_split(rows,int(np.ceil(len(rows)/8))):
                x=np.zeros((len(batch),50,n),np.float32)
                for j,i in enumerate(batch):
                    a,b=np.searchsorted(times,[left[i],right[i]])
                    bins=np.minimum(((times[a:b]-left[i])*50).astype(int),49)
                    np.add.at(x[j],(bins,units[a:b]),1)
                logits=model(torch.from_numpy(x)).numpy()
                margins.extend(logits[:,1]-logits[:,0])
    calibrator=LogisticRegression(C=1,max_iter=1000).fit(np.array(margins)[:,None],cal_y)
    import pandas as pd
    p=pd.read_csv(HERE/"validation_predictions.csv")
    assert not set(cal_ids)&set(p.trial)
    summary={"calibration_trials":len(cal_ids),"coefficient":calibrator.coef_.item(),"intercept":calibrator.intercept_.item()}
    for name,part in p.groupby("condition"):
        prob=calibrator.predict_proba(np.log(part.p1/part.p0).to_numpy()[:,None])
        summary[name]=dict(**evaluate(part.choice.to_numpy(),prob),predicted_class_one=int((prob[:,1]>.5).sum()))
        p.loc[part.index,"calibrated_p1"]=prob[:,1]
    p.to_csv(HERE/"calibrated_predictions.csv",index=False)
    (HERE/"calibration_diagnostic.json").write_text(json.dumps(summary,indent=2))
    print(summary)
if __name__=="__main__":main()
