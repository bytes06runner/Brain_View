"""Fit shared-location local and context readouts. Each CV fold refits location."""
import sys
from config import CFG
import numpy as np
from scipy.optimize import brentq
from remote import ROOT

def fit_grid(x, y, train):
    mu=x[train].mean(0)
    sd=np.maximum(x[train].std(0),1e-10)
    z=(x-mu)/sd
    u,s,v=np.linalg.svd(z[train],full_matrices=False)
    # Match effective degrees of freedom, even with correlated annular features.
    penalty=brentq(lambda a:(s**2/(s**2+a)).sum()-CFG["effective_slope_df"],1e-10,1e7)
    target=np.log(y[train]+.1)
    intercept=target.mean(0)
    coef=(v.T*(s/(s*s+penalty)))@(u.T@(target-intercept))
    pred=np.maximum(np.exp(np.clip(z@coef+intercept,-10,10))-.1,.001)
    return pred,(mu,sd,coef,intercept,penalty)

def readouts(ft,y,train):
    # Pick location using training-only local residuals. Location search is repeated in outer CV.
    local=[fit_grid(x,y,train) for x in ft["local"]]
    scores=np.array([(p[train]-y[train]*np.log(p[train])).mean(0) for p,_ in local])
    loc=scores.argmin(0)
    context=[fit_grid(x,y,train) for x in ft["context"]]
    cols=np.arange(y.shape[1])
    pred=np.stack([np.array([r[0] for r in grids])[loc,:,cols].T for grids in [local,context]])
    weights={"loc":loc}
    for name,grids in [("local",local),("context",context)]:
        for k,label in enumerate(["center","scale","coef","intercept","penalty"]):
            weights[name+"_"+label]=np.array([r[1][k] for r in grids])
    return pred,weights

def fit(sid):
    ft=np.load(ROOT/"data/features.npz")
    events=np.load(ROOT/"data"/f"{sid}-train.npz")
    ids=ft["ids"]
    train=np.flatnonzero(ft["roles"]=="train")
    y=np.zeros((len(ids),len(events["units"])))
    variance=[]
    for i in train:
        trials=events["y"][events["frame"]==ids[i]]
        if len(trials)<2: raise ValueError("missing training repeats")
        y[i]=trials.mean(0)
        variance.append(trials.var(0,ddof=1))
    keep=y[train].sum(0)>0
    y=y[:,keep]
    noise=np.maximum(np.mean(variance,axis=0)[keep],.05)
    cv=np.zeros((2,*y.shape))
    groups=np.unique(ft["groups"][train])
    for fold in np.array_split(np.random.default_rng(CFG["cv_seed"]).permutation(groups),5):
        test=train[np.isin(ft["groups"][train],fold)]
        tr=np.setdiff1d(train,test)
        pred,_=readouts(ft,y,tr)
        cv[:,test]=pred[:,test]
    cv_loss=(cv[:,train]-y[None,train]*np.log(cv[:,train])).mean(1)
    pred,weights=readouts(ft,y,train)
    out=ROOT/"runs"/str(sid)
    np.savez_compressed(out/"fit.npz",pred=pred,cv_loss=cv_loss,cv_predictions=cv[:,train],train=train,unit=events["units"][keep],noise=noise,mean=y[train].mean(0),**weights)
if __name__=="__main__": fit(int(sys.argv[1]))
