"""Pilot controls, including private per-unit schedules and jointly resampled scenes."""
from config import CFG
import numpy as np
import pandas as pd
from remote import ROOT

def diagnostics(sid):
    out=ROOT/"runs"/str(sid)
    fit=np.load(out/"fit.npz")
    ft=np.load(ROOT/"data/features.npz")
    e=np.load(ROOT/"data"/f"{sid}-counts.npz")
    cols=np.isin(e["units"],fit["unit"])
    f=e["frame"]
    y=e["y"][:,cols]
    a,b=fit["pred"]
    pool=ft["ids"][ft["roles"]=="pool"]
    regions=ft["ids"][ft["roles"]=="eval"]
    ranked=pool[np.argsort(-((a-b)**2/fit["noise"])[pool],axis=0)]
    unit=np.arange(a.shape[1])
    ref=np.load(out/"reference.npz")["panel"].mean(0)[0,:2]
    rows=[]
    for seed in range(CFG["paired_seeds"]):
        first={s:np.random.default_rng([seed,int(s)]).permutation(np.flatnonzero(f==s))[0] for s in pool}
        ev=np.zeros(len(unit))
        for t,scenes in enumerate(ranked[:CFG["max_shared_presentations"]],1):
            obs=y[[first[s] for s in scenes],unit]
            ev+=a[scenes,unit]-b[scenes,unit]+obs*np.log(b[scenes,unit]/a[scenes,unit])
            chosen=np.where(ev==0,fit["cv_loss"][1]<fit["cv_loss"][0],ev>0)
            rows.append([seed,t,(np.where(chosen,ref[1],ref[0])-ref.min(0)).mean(),len(np.unique(scenes))])
    pd.DataFrame(rows,columns=["seed","per_unit_budget","regret","distinct_scenes_this_step"]).to_csv(out/"private-schedules.csv",index=False)
    train=fit["train"]
    # Drift compares first/last half of each training image so scene mix cannot explain it.
    shifts=[]
    for s in train:
        yy=y[f==s]
        n=len(yy)//2
        shifts.append(yy[-n:].mean(0)-yy[:n].mean(0))
    pd.DataFrame({"unit":fit["unit"],"late_minus_early_spikes":np.mean(shifts,axis=0)}).to_csv(out/"drift.csv",index=False)
    # Permute shared scene labels of evaluation responses, preserving repeats and simultaneous units.
    response=np.array([y[f==s].mean(0) for s in regions])
    baseline=fit["mean"]
    local=a[regions]
    observed=np.mean(baseline-local+response*np.log(local/baseline))
    rng=np.random.default_rng(923)
    null=np.array([np.mean(baseline-local+response[rng.permutation(len(regions))]*np.log(local/baseline)) for _ in range(999)])
    pd.DataFrame({"observed_local_skill":observed,"null":null}).to_csv(out/"shuffle.csv",index=False)

def sensitivity():
    runs=[ROOT/"runs"/str(sid) for sid in CFG["pilot_sessions"]]
    rng=np.random.default_rng(114)
    loaded=[]
    for p in runs:
        ref=np.load(p/"reference.npz")
        d=np.load(p/"decisions.npz")
        pol=list(d["policies"])
        # Difference of two regrets equals difference of selected losses. Oracle cancels.
        freq=d["choices"][pol.index("uniform"),:,-1].mean(0)-d["choices"][pol.index("noise"),:,-1].mean(0)
        panel=ref["panel"][:,0]
        diff=((panel[:,1]-panel[:,0])*freq).mean(1)
        loaded.append((ref["scenes"],diff))
    assert all(np.array_equal(x[0],loaded[0][0]) for x in loaded)
    data=np.stack([x[1] for x in loaded])
    draws=[]
    for _ in range(2000):
        ii=rng.integers(data.shape[1],size=data.shape[1])
        animals=rng.integers(len(data),size=len(data))
        draws.append([data[:,ii].mean(),data[animals][:,ii].mean()])
    pd.DataFrame(draws,columns=["shared_scene_resample","animal_and_shared_scene_resample"]).to_csv(ROOT/"research/sensitivity.csv",index=False)
if __name__=="__main__":
    import sys
    if len(sys.argv)>1: diagnostics(int(sys.argv[1]))
    else: sensitivity()
