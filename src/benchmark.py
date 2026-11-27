"""Frozen ImageNet ResNet18 global-average-pooled features and train-only ridge."""
import os
from pathlib import Path
import numpy as np
from PIL import Image
from download import ROOT
os.environ["TORCH_HOME"]=str(ROOT/"data/torch")
import torch
from torchvision.models import resnet18, ResNet18_Weights
from fit import fit_grid
import hashlib,json

def extract():
    weight=ResNet18_Weights.IMAGENET1K_V1
    model=resnet18(weights=weight).eval()
    model.fc=torch.nn.Identity()
    ids=np.load(ROOT/"data/features.npz")["ids"]
    result=[]
    torch.set_num_threads(3)
    with torch.inference_mode():
        for batch in np.array_split(ids,15):
            x=torch.stack([weight.transforms()(Image.open(ROOT/"data"/f"natural_scene_{i}.tiff").convert("RGB")) for i in batch])
            result.extend(model(x).numpy())
    np.save(ROOT/"data/resnet.npy",result)
    path=next((ROOT/"data/torch/hub/checkpoints").glob("resnet18-*.pth"))
    (ROOT/"audit/resnet.json").write_text(json.dumps(dict(url=weight.url,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),transforms=str(weight.transforms()),layer="avgpool"),indent=2))

def predict(sid):
    out=ROOT/"runs"/str(sid)
    f=np.load(out/"fit.npz")
    e=np.load(ROOT/"data"/f"{sid}-train.npz")
    y=np.zeros((len(f["pred"][0]),len(f["unit"])))
    for i in f["train"]:
        y[i]=e["y"][e["frame"]==i][:,np.isin(e["units"],f["unit"])].mean(0)
    p,(mu,sd,coef,bias,penalty)=fit_grid(np.load(ROOT/"data/resnet.npy"),y,f["train"])
    np.savez_compressed(out/"benchmark.npz",pred=p,mu=mu,sd=sd,coef=coef,bias=bias,penalty=penalty)
if __name__=="__main__":
    import sys
    if len(sys.argv)==1: extract()
    else: predict(int(sys.argv[1]))
