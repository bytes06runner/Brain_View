"""Choice decoding from real trial windows, with selection inside official training only."""
from pathlib import Path
import csv, hashlib, json, sys
import h5py
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
HERE=Path(__file__).resolve().parent
CACHE=HERE.parents[1]/'data/ibl'
INVENTORY=json.loads((HERE.parent/'eval_inventory.json').read_text())
def score(y,p):
    a,b,c,d=confusion_matrix(y,p>=.5,labels=[0,1]).ravel().tolist()
    err=(p>=.5)!=y
    return dict(tn=a,fp=b,fn=c,tp=d,recall0=a/(a+b),recall1=d/(c+d),bacc=(a/(a+b)+d/(c+d))/2,
                error_auc=roc_auc_score(err,np.minimum(p,1-p)) if len(set(err))==2 else None)
def fit(x,y,penalty):
    return make_pipeline(StandardScaler(),LogisticRegression(C=penalty,class_weight='balanced',solver='liblinear',max_iter=2000,random_state=0)).fit(x,y)
def run(entry):
    size,key,tag=entry
    path=CACHE/Path(key).name
    parts=[]
    with path.open('rb') as fp:
        while chunk:=fp.read(8*1024**2):parts.append(hashlib.md5(chunk).digest())
    assert path.stat().st_size==size and tag.strip('"')==f"{hashlib.md5(b''.join(parts)).hexdigest()}-{len(parts)}"
    with h5py.File(path) as f:
        mouse=str(f['subject'].attrs['id'])
        s=f['spikes/timestamps'][:];u=f['spikes/unit_index'][:]; n=len(f['units/id'])
        assert np.all(s[1:]>=s[:-1])
        t=f['task_aligned_intervals/choice']
        l,r=t['start'][:],t['end'][:]
        samples={}
        for split in ('train','val'):
            dom=f['ts1_'+split+'_domain']
            rows=np.flatnonzero(((l[:,None]>=dom['start'][:])&(r[:,None]<=dom['end'][:])).any(1))
            rows=rows[np.isin(t['choice'][rows],[0,1])]
            yy=t['choice'][rows]
            x=np.zeros((len(rows),10,n),dtype=np.float32)
            for j,i in enumerate(rows):
                assert abs((r[i]-l[i])-1)<.001
                edges=np.linspace(l[i],r[i],11)
                ix=np.searchsorted(s,edges)
                for b,(a,z) in enumerate(zip(ix[:-1],ix[1:])):
                    x[j,b]=np.bincount(u[a:z],minlength=n)
            samples[split]=([x.sum(1),x[:,-1],x.reshape(len(x),-1)],yy,t['trial_index'][rows],l[rows],r[rows])
    X,y,ids,left,right=samples['train'];V,truth,vid,vl,vr=samples['val']
    assert set(ids).isdisjoint(vid)
    options=[]
    oof={}
    for j,name in enumerate(['one_second','last_100ms','ten_bins']):
        for c in (.001,.01,.1):
            preds=np.zeros(len(y))
            for test in np.array_split(np.argsort(left),3):
                allowed=(right<left[test].min()-20)|(left>right[test].max()+20)
                model=fit(X[j][allowed],y[allowed],c)
                preds[test]=model.predict_proba(X[j][test])[:,1]
            oof[(j,c)]=preds
            options.append((balanced_accuracy_score(y,preds>=.5),j,c,name))
    best=max(options,key=lambda z:z[0])
    out=HERE/path.stem;out.mkdir(exist_ok=True)
    pd_rows=zip(ids,y,oof[(best[1],best[2])])
    with (out/'train_oof.csv').open('w') as fp:
        wr=csv.writer(fp);wr.writerow(['trial','choice','p1']);wr.writerows(pd_rows)
    measurements={}
    with (out/'predictions.csv').open('w') as fp:
        wr=csv.writer(fp);wr.writerow(['method','trial','start','movement_onset','choice','p1'])
        for label,j,c in [('baseline',0,.01),('selected',best[1],best[2])]:
            model=fit(X[j],y,c);p=model.predict_proba(V[j])[:,1]
            measurements[label]=score(truth,p)
            wr.writerows(zip([label]*len(p),vid,vl,vr,truth,p))
            scale,lr=model.steps[0][1],model.steps[1][1]
            np.savez_compressed(out/(label+'.npz'),mean=scale.mean_,scale=scale.scale_,coef=lr.coef_,intercept=lr.intercept_)
    record=dict(subject=mouse,session=path.stem,etag=tag,units=n,train=len(y),validation=len(truth),cv=options,chosen=best,metrics=measurements)
    (out/'results.json').write_text(json.dumps(record,indent=2))
    print(mouse,len(y),len(truth),best,measurements,flush=True)
if __name__=='__main__':run(sorted(INVENTORY)[int(sys.argv[1])])
