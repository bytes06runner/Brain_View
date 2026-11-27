"""Independently rebuild ledger choices and scores from counts and frozen rates."""
import sys
import numpy as np
import pandas as pd
from remote import ROOT

def verify(sid):
    out=ROOT/"runs"/str(sid)
    ledger=pd.read_csv(out/"ledger.csv.gz")
    fit=np.load(out/"fit.npz")
    dec=np.load(out/"decisions.npz")
    candidate=np.load(ROOT/"data"/f"{sid}-pool.npz")
    evaluation=np.load(ROOT/"data"/f"{sid}-eval.npz")
    training=np.load(ROOT/"data"/f"{sid}-train.npz")
    sets=[set(d["frame"]) for d in [training,candidate,evaluation]]
    assert all(not sets[j]&sets[i] for i in range(3) for j in range(i))
    bypid=pd.Series(np.arange(len(candidate["pid"])),index=candidate["pid"])
    byunit=pd.Series(np.arange(len(candidate["units"])),index=candidate["units"])
    obs=candidate["y"][bypid.loc[ledger.presentation].values,byunit.loc[ledger.unit].values]
    assert np.array_equal(obs,ledger["count"])
    assert np.array_equal(candidate["frame"][bypid.loc[ledger.presentation]],ledger.scene)
    events=ledger.drop_duplicates(["policy","seed","order","presentation"])
    assert not events.duplicated(["policy","seed","order"]).any()
    assert not events.duplicated(["policy","seed","presentation"]).any()
    assert ledger.groupby(["policy","seed","order"]).unit.nunique().eq(len(fit["unit"])).all()
    ledger["gain"]=ledger.local-ledger.context+ledger["count"]*np.log(ledger.context/ledger.local)
    pred=fit["pred"]
    y=evaluation["y"][:,np.isin(evaluation["units"],fit["unit"])]
    scene=evaluation["frame"]
    difference=np.mean([pred[1,s]-pred[0,s]-y[scene==s].mean(0)*np.log(pred[1,s]/pred[0,s]) for s in np.unique(scene)],0)
    base=fit["cv_loss"][1]<fit["cv_loss"][0]
    scores=pd.read_csv(out/"scores.csv.gz")
    pairs=ledger.groupby(["policy","seed"])
    for i,policy in enumerate(dec["policies"]):
        for seed in range(dec["choices"].shape[1]):
            key=(policy,seed)
            seq=pairs.get_group(key).pivot(index="order",columns="unit",values="gain")[fit["unit"]].cumsum().values if key in pairs.groups else []
            selected=base.copy()
            for t in range(dec["choices"].shape[2]):
                if 0<t<=len(seq): selected=np.where(seq[t-1]==0,base,seq[t-1]>0)
                assert np.array_equal(selected,dec["choices"][i,seed,t])
                assert dec["costs"][i,seed,t]==min(t,len(seq))
            regret=np.mean(selected*difference-np.minimum(difference,0))
            target=scores[(scores.policy==policy)&(scores.seed==seed)&(scores.reference=="full")&(scores.budget==10)].regret.item()
            np.testing.assert_allclose(regret,target,atol=1e-10)
    print(sid,len(ledger),"unit rows;",len(events),"shared acquisitions; all ledger choices, final regrets and budgets verified")
if __name__=="__main__": verify(int(sys.argv[1]))
