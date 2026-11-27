"""Exercise the replay module against deliberately modified private scratch inputs."""
import os
import sys
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
source=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(source/"src"))
import replay
sid=int(sys.argv[2])
data=source/"data"
out=source/"runs"/str(sid)
with tempfile.TemporaryDirectory(dir=source/"data") as d:
    root=Path(d)
    (root/"data").mkdir()
    target=root/"runs"/str(sid)
    target.mkdir(parents=True)
    (target/"fit.npz").symlink_to(out/"fit.npz")
    (root/"data/features.npz").symlink_to(data/"features.npz")
    original=pd.read_csv(out/"ledger.csv.gz").drop_duplicates(["policy","seed","order"])
    delta=int(original.query('policy=="adaptive" and seed==0 and order==3').presentation.item())
    ev=dict(np.load(data/f"{sid}-pool.npz"))
    ev["y"][ev["pid"]==delta]+=300
    np.savez(root/"data"/f"{sid}-pool.npz",**ev)
    replay.ROOT=root
    replay.run(sid)
    changed=pd.read_csv(target/"ledger.csv.gz").drop_duplicates(["policy","seed","order"])
    a=np.load(out/"decisions.npz")
    b=np.load(target/"decisions.npz")
    touched=0
    changed_after=0
    for i,pol in enumerate(a["policies"]):
        for seed in range(a["choices"].shape[1]):
            before=original[(original.policy==pol)&(original.seed==seed)]
            after=changed[(changed.policy==pol)&(changed.seed==seed)]
            row=before[before.presentation==delta]
            limit=int(row.order.item()) if len(row) else 11
            assert list(before[before.order<=limit].presentation)==list(after[after.order<=limit].presentation)
            assert np.array_equal(a["choices"][i,seed,:limit],b["choices"][i,seed,:limit])
            touched+=bool(len(row))
            changed_after+=bool(len(row) and (a["choices"][i,seed,limit:]!=b["choices"][i,seed,limit:]).any())
    print(f"Changed candidate presentation {delta} in {touched} schedules; all pre-reveal choices invariant, {changed_after} changed after reveal. Evaluation and training files absent.")
