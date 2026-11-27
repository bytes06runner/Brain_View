"""Place training, acquisition and scoring events in separate files."""
import sys
import numpy as np
from remote import ROOT

def partition(sid):
    src=np.load(ROOT/"data"/f"{sid}-counts.npz")
    features=np.load(ROOT/"data/features.npz")
    for role in ["train","pool","eval"]:
        mask=np.isin(src["frame"],features["ids"][features["roles"]==role])
        np.savez_compressed(ROOT/"data"/f"{sid}-{role}.npz",units=src["units"],**{k:src[k][mask] for k in ["frame","pid","start","y"]})
if __name__=="__main__": partition(int(sys.argv[1]))
