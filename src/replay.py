"""Shared replay with scoring data excluded from the acquisition interface."""
import gzip
import csv
import sys
from config import CFG
import numpy as np
from scipy.special import expit
from scipy.stats import poisson
from remote import ROOT
POLICIES=("uniform","diversity","raw","poisson","noise","pairs","adaptive","stop")
SEEDS=CFG["paired_seeds"]
BUDGET=CFG["max_shared_presentations"]

class Pool:
    def __init__(self, scenes, events, columns, seed):
        self.trials={}
        for i in scenes:
            rows=np.flatnonzero(events["frame"]==i)
            rows=np.random.default_rng([seed,int(i)]).permutation(rows)
            self.trials[i]=list(zip(events["pid"][rows],events["y"][rows][:,columns]))
        self.used={i:0 for i in scenes}
    def reveal(self,scene):
        j=self.used[scene]
        pid,y=self.trials[scene][j]
        self.used[scene]+=1
        return pid,y

def expected_gain(a,b,p,weight):
    # Summing posterior Bayes error over future counts integrates over both hypotheses.
    upper=int(poisson.ppf(1-1e-9,max(a.max(),b.max())))
    k=np.arange(upper+1)[:,None]
    err=np.minimum(p*poisson.pmf(k,a),(1-p)*poisson.pmf(k,b)).sum(0)
    return np.mean(weight*(np.minimum(p,1-p)-err))

def run(sid):
    out=ROOT/"runs"/str(sid)
    ft=np.load(ROOT/"data/features.npz")
    fitted=np.load(out/"fit.npz")
    ev=np.load(ROOT/"data"/f"{sid}-pool.npz")
    scenes=ft["ids"][ft["roles"]=="pool"]
    assert np.array_equal(ft["ids"],np.arange(len(ft["ids"])))
    mask=np.isin(ev["frame"],scenes)
    events={k:ev[k][mask] for k in ["pid","y","frame"]}
    cols=np.isin(ev["units"],fitted["unit"])
    a,b=fitted["pred"]
    sq=(a-b)**2
    norm=sq/fitted["noise"]
    sym=(a-b)*(np.log(a)-np.log(b))
    dist=np.linalg.norm(ft["small"][:,None]-ft["small"][None,:],axis=-1)
    init=fitted["cv_loss"][1]<fitted["cv_loss"][0]
    choices=np.zeros((len(POLICIES),SEEDS,BUDGET+1,len(init)),bool)
    costs=np.zeros(choices.shape[:3],int)
    with gzip.open(out/"ledger.csv.gz","wt",newline="") as f:
        wr=csv.writer(f)
        wr.writerow(["policy","seed","order","scene","presentation","unit","count","local","context"])
        for pi,policy in enumerate(POLICIES):
            for seed in range(SEEDS):
                pool=Pool(scenes,events,cols,seed)
                evidence=np.zeros(len(init))
                choices[pi,seed,0]=init
                order=np.random.default_rng(seed).permutation(scenes)
                history=[]
                for t in range(1,BUDGET+1):
                    available=np.array([s for s in scenes if pool.used[s]<len(pool.trials[s])])
                    new=np.array([s for s in available if not pool.used[s]])
                    if policy=="uniform": scene=order[t-1]
                    elif policy=="pairs": scene=order[(t-1)//2]
                    elif policy=="diversity":
                        scene=order[0] if not history else new[np.argmax(dist[np.ix_(new,history)].min(1))]
                    elif policy in ("adaptive","stop"):
                        p=expit(evidence)
                        utility=(norm[available]*(p*(1-p))).mean(1)/np.array([1+pool.used[s] for s in available])
                        scene=available[utility.argmax()]
                        if policy=="stop" and expected_gain(b[scene],a[scene],p,np.abs(np.diff(fitted["cv_loss"],axis=0)[0]))<CFG["stop_risk_gain_nats"]:
                            choices[pi,seed,t:]=choices[pi,seed,t-1]
                            costs[pi,seed,t:]=t-1
                            break
                    else:
                        utility={"raw":sq,"poisson":sym,"noise":norm}[policy]
                        scene=new[np.argmax(utility[new].mean(1))]
                    pid,y=pool.reveal(scene)
                    history.append(scene)
                    evidence+=a[scene]-b[scene]+y*(np.log(b[scene])-np.log(a[scene]))
                    choices[pi,seed,t]=np.where(evidence==0,init,evidence>0)
                    costs[pi,seed,t]=t
                    wr.writerows((policy,seed,t,scene,pid,u,int(v),pa,pb) for u,v,pa,pb in zip(fitted["unit"],y,a[scene],b[scene]))
    np.savez_compressed(out/"decisions.npz",choices=choices,costs=costs,policies=POLICIES)
if __name__=="__main__": run(int(sys.argv[1]))
