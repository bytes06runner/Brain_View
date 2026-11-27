import json
from config import CFG
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import t
from remote import ROOT

def report():
    runs=[ROOT/"runs"/str(sid) for sid in CFG["pilot_sessions"]]
    scores=pd.concat([pd.read_csv(p/"scores.csv.gz") for p in runs])
    measurements=[]
    fig,axes=plt.subplots(1,len(runs),figsize=(4.8*len(runs),4.3),sharey=True,squeeze=False)
    for p,ax in zip(runs,axes.flat):
        audit=json.loads((p/"ingestion.json").read_text())
        sub=scores[(scores.session==audit["session"])&(scores.reference=="full")]
        units=pd.read_csv(p/"units.csv")
        delta=units.local_minus_context_full
        zero=sub[sub.budget==0].regret.mean()
        for policy,color in [("uniform","#62646c"),("noise","#146a8b"),("adaptive","#c66023")]:
            x=sub[sub.policy==policy].groupby("spent").regret
            q=x.quantile([.1,.9]).unstack()
            ax.fill_between(q.index,q[.1],q[.9],color=color,alpha=.12)
            ax.plot(x.mean(),color=color,label=policy)
        ax.axhline(zero,color="#554081",linestyle="--",label="training CV")
        ax.set(title=f'Mouse {audit["subject"]} · {len(units)} units',xlabel="Shared presentations spent",xticks=[0,1,3,5,10])
        ax.spines[["top","right"]].set_visible(False)
        at=scores[(scores.session==audit["session"])&(scores.budget==10)&(scores.reference=="full")].pivot(index="seed",columns="policy",values="regret")
        halves=scores[(scores.session==audit["session"])&(scores.budget==0)].groupby("reference").regret.mean()
        d=np.load(p/"decisions.npz")
        z=d["choices"][list(d["policies"]).index("noise"),:,-1].mean(0)
        measurements.append(dict(session=audit["session"],mouse=audit["subject"],units=len(units),agreement=float(((units.local_minus_context_odd>0)==(units.local_minus_context_even>0)).mean()),near_ties=float((delta.abs()<.01).mean()),zero_full=zero,zero_odd=halves.odd,zero_even=halves.even,uniform=at.uniform.mean(),noise=at.noise.mean(),primary=(at.uniform-at.noise).mean(),seed_change_probability=float((2*z*(1-z)*len(at)/(len(at)-1)).mean()),stop_spent=sub[(sub.policy=="stop")&(sub.budget==10)].spent.mean(),stop_regret=at.stop.mean(),**{k:units[k].mean() for k in ["local","context","mean","resnet"]}))
    axes.flat[0].set_ylabel("Held-out regret (nats / unit / presentation)")
    axes.flat[-1].legend(frameon=False,fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT/"research/pilot-cost.png",dpi=170)
    rows=pd.DataFrame(measurements)
    rows.to_csv(ROOT/"research/animals.csv",index=False)
    by=scores.groupby(["reference","policy","budget","session"])[["spent","regret"]].mean().groupby(level=[0,1,2]).mean()
    by.to_csv(ROOT/"research/policy-summary.csv")
    effect=rows.primary.mean()
    half=t.ppf(.975,len(rows)-1)*rows.primary.sem()
    print(rows.to_string(index=False))
    print("paired effect and descriptive t interval",effect,effect-half,effect+half)
if __name__=="__main__": report()
