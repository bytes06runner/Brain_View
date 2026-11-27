"""Small single-recording transfer run using the published NDT Stitch encoder."""
import csv
import hashlib
import json
import sys
import h5py
import numpy as np
import torch
from torch import nn
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from start import HERE, CACHE, KEY, Path
from fetch import verify_model

SEED=331
torch.manual_seed(SEED)
torch.set_num_threads(4)

def in_split(start,end,domain):
    return np.any((start[:,None]>=domain["start"][:])&(end[:,None]<=domain["end"][:]),axis=1)

def make_data(f):
    table=f["task_aligned_intervals/choice"]
    left,right=table["start"][:],table["end"][:]
    idx={}
    for split in ["train","val"]:
        rows=np.flatnonzero(in_split(left,right,f["ts1_"+split+"_domain"]))
        # Read labels only for the chosen split.
        rows=rows[np.isin(table["choice"][rows],[0,1])]
        if split=="train" and len(rows)>96:
            rows=np.sort(np.random.default_rng(SEED).choice(rows,96,replace=False))
        idx[split]=rows
    assert not set(idx["train"])&set(idx["val"])
    assert all(len(v)>0 for v in idx.values())
    n=len(f["units/id"])
    # Read neural events only. Labels for test trials never enter the pilot.
    times=f["spikes/timestamps"][:]
    units=f["spikes/unit_index"][:]
    assert np.all(np.diff(times)>=0)
    out={}
    for k,rows in idx.items():
        x=np.zeros((len(rows),50,n),np.float32)
        for j,i in enumerate(rows):
            assert np.isclose(right[i]-left[i],1.0,atol=0.001)
            a,b=np.searchsorted(times,[left[i],right[i]])
            bins=np.minimum(((times[a:b]-left[i])*50).astype(int),49)
            np.add.at(x[j],(bins,units[a:b]),1)
        out[k]=(torch.from_numpy(x),torch.tensor(table["choice"][rows],dtype=torch.long),table["trial_index"][rows])
    return out

class Decoder(nn.Module):
    def __init__(self,n,state):
        super().__init__()
        layer=nn.TransformerEncoderLayer(256,8,1028,dropout=0.,norm_first=True,batch_first=True)
        self.encoder=nn.TransformerEncoder(layer,13,norm=nn.LayerNorm(256),enable_nested_tensor=False)
        self.encoder.load_state_dict({k.removeprefix("encoder."):v for k,v in state.items() if k.startswith("encoder.")},strict=True)
        self.encoder.requires_grad_(False)
        self.register_buffer("position",state["position_emb.weight"])
        self.adapter=nn.Linear(n,256)
        self.token=nn.Parameter(torch.zeros(1,1,256))
        self.head=nn.Linear(256,2)
    def forward(self,x):
        emb=self.adapter(x)+self.position
        seq=torch.cat((self.token.expand(len(x),-1,-1),emb),1)
        return self.head(self.encoder(seq)[:,1:].mean(1))

def evaluate(y,p):
    wrong=(p.argmax(1)!=y).astype(int)
    alarm=1-p.max(1)
    return dict(n=len(y),errors=int(wrong.sum()),error_prevalence=float(wrong.mean()),balanced_accuracy=float(balanced_accuracy_score(y,p.argmax(1))),error_auc=float(roc_auc_score(wrong,alarm)) if len(set(wrong))==2 else None,error_ap=float(average_precision_score(wrong,alarm)) if wrong.any() else None)

def main():
    digest=verify_model()
    audit=json.loads((HERE/"session_audit.json").read_text())
    with h5py.File(CACHE/Path(KEY).name) as f:
        u=f["units"]
        probe=u["probe_id"].asstr()[:]==audit["probe"]
        raw=u["rawInd"][:][probe]
        axial=u["axial_um"][:][probe]
        pairs=np.unique(np.column_stack([raw,axial]),axis=0)
        assert np.all(np.diff(pairs[:,0])>0) and np.all(np.diff(pairs[:,1])>=0)
        print("geometry verified",len(pairs),flush=True)
        data=make_data(f)
    x,y,train_ids=data["train"]
    v,target,ids=data["val"]
    state=torch.load(CACHE/"ndt_stitch.pt",map_location="cpu",weights_only=False,mmap=True)["model_state_dict"]
    model=Decoder(x.shape[-1],state)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001)
    for epoch in range(2):
        for batch in torch.randperm(len(x)).split(8):
            opt.zero_grad()
            nn.functional.cross_entropy(model(x[batch]),y[batch]).backward()
            opt.step()
        print("adaptation pass",epoch+1,flush=True)
    torch.save({k:p.detach() for k,p in model.named_parameters() if p.requires_grad},CACHE/"pilot-adapter.pt")
    preds={}
    rows=[]
    summary={}
    with torch.inference_mode():
        model.eval()
        for name,masked in {"clean":[],**audit["unit_indices"]}.items():
            perturbed=v.clone()
            lost=int(perturbed[:,:,masked].sum())
            perturbed[:,:,masked]=0
            p=torch.cat([model(b).softmax(1) for b in perturbed.split(8)]).numpy()
            preds[name]=p
            summary[name]={**evaluate(target.numpy(),p),"units_removed":len(masked),"spikes_removed":lost}
            rows.extend((int(i),name,int(label),float(prob[0]),float(prob[1])) for i,label,prob in zip(ids,target,p))
    y_val=target.numpy()
    rng=np.random.default_rng(331)
    # Contiguous trial blocks within ordered validation rows, conditional on this session.
    diffs=[]
    for _ in range(999):
        starts=rng.integers(0,len(ids),size=(len(ids)+7)//8)
        sel=((starts[:,None]+np.arange(8))%len(ids)).ravel()[:len(ids)]
        auc=[]
        for name in ["block","random"]:
            p=preds[name][sel];wrong=p.argmax(1)!=y_val[sel]
            if len(np.unique(wrong))<2:break
            auc.append(roc_auc_score(wrong,1-p.max(1)))
        if len(auc)==2:diffs.append(auc[0]-auc[1])
    with (HERE/"validation_predictions.csv").open("w") as f:
        writer=csv.writer(f);writer.writerow(["trial","condition","choice","p0","p1"]);writer.writerows(rows)
    summary.update(session=audit["session"],train_trial_ids=train_ids.tolist(),checkpoint_sha256=digest,paired_auc_block_minus_random_interval=np.quantile(diffs,[.025,.975]).tolist() if diffs else None,valid_bootstrap_draws=len(diffs))
    (HERE/"pilot_result.json").write_text(json.dumps(summary,indent=2))
    print({k:summary[k] for k in preds})
if __name__=="__main__":main()
