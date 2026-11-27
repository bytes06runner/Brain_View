"""Read the selected recording intervals and ragged spike arrays from NWB."""
import json
import sys
from config import CFG
import numpy as np
import pandas as pd
from remote import session, ROOT

def ingest(sid):
    lo,hi=CFG["window_seconds"]
    with session(sid) as f:
        p=f["intervals/natural_scenes_presentations"]
        frame=p["frame"][:].astype(int)
        start=p["start_time"][:]
        stop=p["stop_time"][:]
        valid=(frame>=0)&(stop-start>=hi)&np.isfinite(start)
        invalid=0
        if "intervals/invalid_times" in f:
            g=f["intervals/invalid_times"]
            for l,r in zip(g["start_time"][:],g["stop_time"][:]):
                valid &= ~((start+lo < r)&(start+hi > l))
                invalid+=1
        order=np.flatnonzero(valid)[np.argsort(start[valid])]
        e=f["general/extracellular_ephys/electrodes"]
        where=dict(zip(e["id"][:],e["location"].asstr()[:]))
        u=f["units"]
        visp=np.array([where[i]=="VISp" for i in u["peak_channel_id"][:]])
        qc=visp&(u["quality"].asstr()[:]=="good")&(u["presence_ratio"][:]>CFG["min_presence_exclusive"])&(u["amplitude_cutoff"][:]<CFG["max_amplitude_cutoff_exclusive"])&(u["isi_violations"][:]<CFG["max_isi_violations_exclusive"])
        idx=np.flatnonzero(qc)
        ends=np.r_[0,u["spike_times_index"][:]].astype(np.int64)
        ids=u["id"][:][idx]
        counts=[]
        for j,k in enumerate(idx):
            spikes=u["spike_times"][ends[k]:ends[k+1]]
            if np.any(np.diff(spikes)<0): raise ValueError("unsorted spike train")
            counts.append(np.searchsorted(spikes,start[order]+hi)-np.searchsorted(spikes,start[order]+lo))
            if j==0:
                t=start[order[0]]
                direct=int(np.count_nonzero((spikes>=t+lo)&(spikes<t+hi)))
                assert direct==counts[-1][0]
                print(sid,len(idx),"eligible units; first count",direct,flush=True)
        out=ROOT/"runs"/str(sid)
        out.mkdir(exist_ok=True)
        np.savez_compressed(ROOT/"data"/f"{sid}-counts.npz",y=np.array(counts).T,units=ids,frame=frame[order],pid=p["id"][:][order],start=start[order])
        audit=dict(session=sid,subject=f["general/subject/subject_id"].asstr()[()],specimen=int(pd.read_csv(ROOT/"audit/sessions.csv").set_index("id").loc[sid,"specimen_id"]),raw=len(frame),blanks=int((frame<0).sum()),kept=len(order),invalid_intervals=invalid,visp=int(visp.sum()),qc=len(ids),duration_quantiles_s=np.quantile(stop-start,[0,.5,1]).tolist(),repeats=pd.Series(frame[order]).value_counts().sort_index().to_dict(),first_check=dict(unit=int(ids[0]),presentation=int(p["id"][order[0]]),count=direct,onset=float(start[order[0]])),nwb_version=str(f.attrs.get("nwb_version")),clock="NWB start_time and spike_times, seconds since common reference")
        (out/"ingestion.json").write_text(json.dumps(audit,indent=2))
        print(sid,"finished",flush=True)

if __name__=="__main__": ingest(int(sys.argv[1]))
