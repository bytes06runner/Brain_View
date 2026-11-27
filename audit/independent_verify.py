"""External audit: independently bin raw spikes, join identities, and rebuild curves."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("checkout",type=Path)
parser.add_argument("output",type=Path)
args = parser.parse_args()
sys.path.insert(0,str(args.checkout.resolve()/"src"))
from remote import session

traces=[]
for folder in sorted((args.checkout/"runs").glob("*")):
    sid=int(folder.name)
    fit=np.load(folder/"fit.npz")
    local,context=fit["pred"]
    with session(sid) as nwb:
        tbl=nwb["intervals/natural_scenes_presentations"]
        ids,frames,starts,stops=[tbl[k][:] for k in ["id","frame","start_time","stop_time"]]
        good=(frames>=0)&((stops-starts)>=.23)
        for lo,hi in zip(nwb["intervals/invalid_times/start_time"][:],nwb["intervals/invalid_times/stop_time"][:]):
            good &= (starts+.23<=lo)|(starts+.03>=hi)
        idx=np.flatnonzero(good)
        idx=idx[np.argsort(starts[idx])]
        ids,frames,starts=ids[idx],frames[idx].astype(int),starts[idx]
        assert np.all(np.diff(starts)>=.20)
        raw=nwb["units"]
        positions={u:i for i,u in enumerate(raw["id"][:])}
        ends=np.r_[0,raw["spike_times_index"][:]].astype(int)
        y=[]
        for unit in fit["unit"]:
            i=positions[unit]
            spikes=raw["spike_times"][ends[i]:ends[i+1]]
            # Place each spike into its latest eligible onset; production counts with two searches per trial.
            bucket=np.searchsorted(starts+.03,spikes,side="right")-1
            take=(bucket>=0)&(spikes<starts[bucket]+.23)
            y.append(np.bincount(bucket[take],minlength=len(ids)))
    raw_counts=np.array(y).T
    all_counts=np.load(args.checkout/"data"/f"{sid}-counts.npz")
    assert np.array_equal(all_counts["pid"],ids)
    assert np.array_equal(raw_counts,all_counts["y"][:,np.isin(all_counts["units"],fit["unit"])])
    ft=np.load(args.checkout/"data/features.npz")
    eval_ids=ft["ids"][ft["roles"]=="eval"]
    delta=np.mean([context[s]-local[s]+raw_counts[frames==s].mean(0)*(np.log(local[s])-np.log(context[s])) for s in eval_ids],axis=0)
    ledger=pd.read_csv(folder/"ledger.csv.gz").drop_duplicates(["policy","seed","order","presentation"])
    rowmap=dict(zip(ids,range(len(ids))))
    ref=pd.read_csv(folder/"scores.csv.gz").query('reference=="full"').set_index(["policy","seed","budget"])
    for (policy,seed),q in ledger.groupby(["policy","seed"]):
        assert q.order.is_unique and q.presentation.is_unique
        selected=fit["cv_loss"][1]<fit["cv_loss"][0]
        evidence=np.zeros(len(selected))
        for t in range(len(q)+1):
            if t:
                r=q[q.order==t].iloc[0]
                s=int(r.scene)
                obs=raw_counts[rowmap[r.presentation]]
                evidence+=local[s]-context[s]+obs*(np.log(context[s])-np.log(local[s]))
                selected=np.where(evidence==0,fit["cv_loss"][1]<fit["cv_loss"][0],evidence>0)
            regret=np.mean(np.where(selected,delta,0)-np.minimum(delta,0))
            np.testing.assert_allclose(regret,ref.loc[(policy,seed,t),"regret"],atol=1.e-12)
            traces.append((sid,policy,seed,t,regret))
    print(sid,len(ids),len(y),len(ledger),"verified",flush=True)
pd.DataFrame(traces,columns=["session","policy","seed","budget","regret"]).groupby(["session","policy","budget"]).regret.mean().to_csv(args.output)
