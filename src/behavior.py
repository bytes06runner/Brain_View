"""Training-only running-state and temporal-order sensitivity."""
import json,sys
from config import CFG
import numpy as np
from scipy.stats import spearmanr
from remote import session, ROOT

def audit(sid):
    lo,hi=CFG["window_seconds"]
    ev=np.load(ROOT/"data"/f"{sid}-train.npz")
    with session(sid) as f:
        g=f["processing/running/running_speed"]
        ts=g["timestamps"][:]
        speed=g["data"][:]
        units=g["data"].attrs.get("unit","unknown")
    vals=[]
    for t in ev["start"]:
        a,b=np.searchsorted(ts,[t+lo,t+hi])
        vals.append(np.nanmean(speed[a:b]) if b>a else np.nan)
    vals=np.array(vals)
    y=ev["y"].mean(1)
    for s in np.unique(ev["frame"]):
        m=ev["frame"]==s
        y[m]-=y[m].mean()
        vals[m]-=np.nanmean(vals[m])
    mask=np.isfinite(vals)
    result=dict(speed_unit=str(units),train_trials=len(y),aligned=int(mask.sum()),speed_residual_rho=float(spearmanr(vals[mask],y[mask]).statistic),time_residual_rho=float(spearmanr(ev["start"],y).statistic))
    (ROOT/"runs"/str(sid)/"behavior.json").write_text(json.dumps(result,indent=2))
if __name__=="__main__": audit(int(sys.argv[1]))
