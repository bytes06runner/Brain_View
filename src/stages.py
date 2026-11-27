"""Fingerprint each computation and validate consumed artifacts before running a stage."""
import functools
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from download import ROOT, objects

def digest(path):
    with (ROOT/path).open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()

def specs(sid):
    counts=f"data/{sid}-counts.npz"
    features="data/features.npz"
    r=f"runs/{sid}/"
    roles=[f"data/{sid}-{s}.npz" for s in ("train","pool","eval")]
    images=["data/"+Path(k).name for k in objects if k.endswith(".tiff")]
    return {
        "images":(["download"],[],images),
        "features":(["features"],images,[features]),
        "resnet":(["benchmark"],images+[features],["data/resnet.npy","audit/resnet.json"]),
        "ingest":(["ingest","remote"],["audit/sessions.csv"],[counts,r+"ingestion.json"]),
        "partition":(["partition"],[features,counts],roles),
        "fit":(["fit"],[roles[0],features],[r+"fit.npz"]),
        "benchmark":(["benchmark","fit"],[roles[0],r+"fit.npz","data/resnet.npy"],[r+"benchmark.npz"]),
        "replay":(["replay"],[roles[1],features,r+"fit.npz"],[r+"ledger.csv.gz",r+"decisions.npz"]),
        "score":(["score"],[roles[2],features,r+"fit.npz",r+"benchmark.npz",r+"decisions.npz"],[r+"reference.npz",r+"scores.csv.gz",r+"units.csv"]),
        "diagnostics":(["diagnostics"],[counts,features,r+"fit.npz",r+"reference.npz"],[r+"private-schedules.csv",r+"shuffle.csv",r+"drift.csv"]),
        "behavior":(["behavior","remote"],[roles[0]],[r+"behavior.json"]),
    }

def execute(stage,sid):
    stages=specs(sid)
    shared={"images","features","resnet"}
    producers={o:s for s,(_,_,outs) in stages.items() for o in outs}
    stamp_dir=ROOT/"audit/provenance"
    stamp_dir.mkdir(exist_ok=True)
    def manifest(s):
        return stamp_dir/(s+("" if s in shared else "-"+str(sid))+".json")
    @functools.lru_cache(None)
    def code(s):
        paths=["src/"+x+".py" for x in set(stages[s][0])|{"config","download","stages"}]
        paths+=["research/config.json","requirements.lock","audit/bucket.xml"]
        return {p:digest(p) for p in sorted(paths)}
    @functools.lru_cache(None)
    def ancestry(s):
        p=manifest(s)
        if not p.exists(): raise RuntimeError(f"Run stage {s} first")
        record=json.loads(p.read_text())
        if record["code"]!=code(s):
            raise RuntimeError(f"Stale code/config for {s}. Rebuild in stage order.")
        for dep,h in record["inputs"].items():
            parent=producers.get(dep)
            previous=ancestry(parent)["outputs"][dep] if parent else digest(dep)
            if previous!=h:
                raise RuntimeError(f"Stale input {dep} for {s}. Rebuild in stage order.")
        return record
    def check(s,out):
        if ancestry(s)["outputs"].get(out)!=digest(out):
            raise RuntimeError(f"Stale {out}. Rerun stage {s}.")
    if stage=="report-check":
        for name in ("score","replay","ingest"):
            for out in stages[name][2]:
                if out.startswith("runs/"):
                    check(name,out)
        return
    scripts,inputs,outputs=stages[stage]
    for dep in inputs:
        if dep in producers: check(producers[dep],dep)
    inputs_hash={p:digest(p) for p in inputs}
    keys=code(stage)
    p=manifest(stage)
    if p.exists():
        old=json.loads(p.read_text())
        if old["inputs"]==inputs_hash and old["code"]==keys and all((ROOT/o).exists() and digest(o)==old["outputs"].get(o) for o in outputs):
            return
    script={"images":"download","resnet":"benchmark"}.get(stage,scripts[0])
    subprocess.run([sys.executable,str(ROOT/"src"/(script+".py"))]+([] if stage in shared else [str(sid)]),check=True)
    record={"stage":stage,"session":None if stage in shared else sid,"code":keys,"inputs":inputs_hash,"outputs":{o:digest(o) for o in outputs}}
    with tempfile.NamedTemporaryFile(mode="w",dir=stamp_dir,delete=False) as tmp:
        json.dump(record,tmp,indent=2)
    os.replace(tmp.name,p)
if __name__=="__main__":execute(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 0)
