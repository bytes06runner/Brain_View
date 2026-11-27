"""Audit one real TS1 recording and build blinded, paired peak-site dropout masks."""
import hashlib
import json
from pathlib import Path
import subprocess

import fsspec
import h5py
import numpy as np
import requests

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "data/ibl"
INVENTORY = json.loads((HERE/"eval_inventory.json").read_text())
SIZE, KEY, ETAG = min(INVENTORY)
URL = "https://brain-wide-bench.s3.amazonaws.com/" + KEY
PIN = "67368470fad2c1ee5044503a5dfbff34d132e276"
MODEL = "nerdslab/ibl-bwb-ndt_stitch"

def source():
    response = requests.head(URL,headers={"If-Match":ETAG},timeout=30)
    response.raise_for_status()
    assert response.headers["ETag"] == ETAG and int(response.headers["Content-Length"]) == SIZE
    return fsspec.open(URL,"rb",block_size=131072,cache_type="blockcache",headers={"If-Match":ETAG}).open()

def main():
    with source() as raw, h5py.File(raw,"r") as recording:
        units=recording["units"]
        print(list(units),list(recording),flush=True)
        ids=units["id"].asstr()[:]
        probe=units["probe_id"].asstr()[:]
        sites=units["rawInd"][:].astype(int)
        assert len(set(ids))==len(ids) and (sites>=0).all() and (sites<384).all()
        selected=sorted(set(probe))[0]
        rng=np.random.default_rng(20261127)
        # Physical channel IDs are sampled even when a channel carries no sorted units.
        lo=int(rng.integers(0,384-32+1))
        block=np.arange(lo,lo+32)
        random=np.sort(rng.choice(384,32,replace=False))
        masks={k:np.flatnonzero((probe==selected)&np.isin(sites,v)).tolist() for k,v in [("block",block),("random",random)]}
        meta=dict(source=URL,etag=ETAG,session=Path(KEY).stem,bytes=SIZE,unit_count=len(ids),
                  probe=selected,probes=sorted(set(probe)),site_index="probe-local rawInd",
                  channel_universe=384,block_sites=block.tolist(),random_sites=random.tolist(),
                  unit_indices=masks,distinct_observed_peak_sites=len(np.unique(sites[probe==selected])),
                  recording_groups=list(recording),split_keys=[k for k in recording if "domain" in k or "split" in k],
                  upstream_commit=subprocess.check_output(["git","-C",str(CACHE/"upstream"),"rev-parse","HEAD"],text=True).strip())
        (HERE/"session_audit.json").write_text(json.dumps(meta,indent=2))
        print("unit count / units affected",len(ids),{k:len(v) for k,v in masks.items()})

if __name__=="__main__": main()
