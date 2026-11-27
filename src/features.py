"""Spatially localized oriented-gradient energies and annular context."""
from pathlib import Path
from config import CFG
import numpy as np
from PIL import Image
from scipy.ndimage import sobel
from scipy.cluster.hierarchy import fclusterdata
from download import ROOT

def prepare():
    files = sorted((ROOT/"data").glob("natural_scene_*.tiff"), key=lambda p:int(p.stem.split("_")[-1]))
    ids = np.array([int(p.stem.split("_")[-1]) for p in files])
    assert len(ids) == sum(k.endswith(".tiff") for k in __import__("download").objects)
    images = np.stack([np.asarray(Image.open(p).convert("L").resize((64,48),Image.Resampling.BOX),float)/255 for p in files])
    small = images.reshape(len(images),12,4,16,4).mean((2,4)).reshape(len(images),-1)
    groups = fclusterdata(small,0.025*np.sqrt(small.shape[1]),method="single",criterion="distance")
    seq = np.random.default_rng(CFG["scene_seed"]).permutation(np.unique(groups))
    a,b = int(len(seq)*.60),int(len(seq)*.80)
    roles = np.select([np.isin(groups,seq[:a]),np.isin(groups,seq[a:b])],["train","pool"], default="eval")
    y,x = np.mgrid[:48,:64]
    # Apply spatial derivatives per image; scipy's N-D Sobel also smooths other axes.
    gx = np.stack([sobel(im,axis=1) for im in images])
    gy = np.stack([sobel(im,axis=0) for im in images])
    maps = np.stack([np.abs(gx*np.cos(t)+gy*np.sin(t)) for t in np.arange(4)*np.pi/4],axis=-1)
    loc,ctx=[],[]
    for cy in [12,24,36]:
        for cx in [16,32,48]:
            rad = np.hypot(y-cy,x-cx)
            left = (rad<=8)&(x<cx)
            right = (rad<=8)&(x>=cx)
            parts=[maps[:,mask].mean(1) for mask in [left,right,rad<=8,(rad>8)&(rad<=16)]]
            loc.append(np.column_stack(parts[:2]))
            ctx.append(np.column_stack(parts[2:]))
    np.savez(ROOT/"data/features.npz",ids=ids,groups=groups,roles=roles,local=np.array(loc),context=np.array(ctx),small=small)

if __name__ == "__main__": prepare()
