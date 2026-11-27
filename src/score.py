"""Open evaluation responses after choices have been saved."""
import json
import sys
import numpy as np
import pandas as pd
from scipy.special import gammaln
from remote import ROOT

def score(sid):
    out=ROOT/"runs"/str(sid)
    f=np.load(out/"fit.npz")
    d=np.load(out/"decisions.npz")
    ft=np.load(ROOT/"data/features.npz")
    ev=np.load(ROOT/"data"/f"{sid}-eval.npz")
    cols=np.isin(ev["units"],f["unit"])
    scenes=ft["ids"][ft["roles"]=="eval"]
    preds=[*f["pred"],np.broadcast_to(f["mean"],f["pred"][0].shape),np.load(out/"benchmark.npz")["pred"]]
    panel=[]
    for i in scenes:
        y=ev["y"][ev["frame"]==i][:,cols]
        assert len(y)>=2
        m=len(y)//2*2
        panel.append([[np.mean(p[i]-ys*np.log(p[i])+gammaln(ys+1),axis=0) for p in preds] for ys in (y,y[:m:2],y[1:m:2])])
    panel=np.array(panel) # scene, reference, model, unit
    np.savez_compressed(out/"reference.npz",panel=panel,scenes=scenes)
    loss=panel.mean(0)
    df=pd.DataFrame({"unit":f["unit"],**{k:loss[0,j] for j,k in enumerate(["local","context","mean","resnet"])}})
    for j,k in enumerate(["full","odd","even"]): df["local_minus_context_"+k]=loss[j,0]-loss[j,1]
    df["zero_context"]=f["cv_loss"][1]<f["cv_loss"][0]
    df.to_csv(out/"units.csv",index=False)
    records=[]
    for pi,policy in enumerate(d["policies"]):
        choice=d["choices"][pi]
        for j,ref in enumerate(["full","odd","even"]):
            regret=np.where(choice,loss[j,1],loss[j,0])-loss[j,:2].min(0)
            for seed in range(len(choice)):
                records.extend((sid,policy,seed,t,ref,c,r) for t,(c,r) in enumerate(zip(d["costs"][pi,seed],regret[seed].mean(-1))))
    pd.DataFrame(records,columns=["session","policy","seed","budget","reference","spent","regret"]).to_csv(out/"scores.csv.gz",index=False)
if __name__=="__main__": score(int(sys.argv[1]))
