"""Measure overlap of the inspected real interval with public behavior windows, without labels."""
import json
import fsspec,h5py,numpy as np
from clean import CACHE,HERE,INVENTORY,Path
from concurrent.futures import ThreadPoolExecutor
def run(p):
    s=json.loads(p.read_text())
    _,key,etag=next(e for e in INVENTORY if Path(e[1]).stem==s['session'])
    url='https://brain-wide-bench.s3.amazonaws.com/'+key
    with fsspec.open(url,'rb',block_size=131072,cache_type='blockcache',headers={'If-Match':etag}) as raw,h5py.File(raw) as f:
        choice=f['task_aligned_intervals/choice']
        left,right=choice['start'][:],choice['end'][:]
        hit=s['strongest']
        overlap=(left<hit['end_s'])&(right>hit['start_s'])
        split={}
        for k in ('train','val'):
            d=f['ts1_'+k+'_domain']
            allowed=((left[:,None]>=d['start'][:])&(right[:,None]<=d['end'][:])).any(1)
            split[k]=choice['trial_index'][:][overlap&allowed].tolist()
    data=np.load(CACHE/'candidates'/s['probe']/'counts.npz')
    counts,edges=data['counts'],data['edges']
    group=np.lib.stride_tricks.sliding_window_view(counts,32,axis=1).sum(-1)
    bg=counts.sum(1)[:,None]-group
    med=np.median(group,axis=0)
    ratio=group/np.maximum(med,1)
    rank=np.maximum(ratio[:-1],ratio[1:])
    valid=((med>=100)&(np.median(bg,axis=0)>0)&(np.minimum(bg[:-1],bg[1:])>=.5*np.median(bg,axis=0)))
    # 'allowed' is the official val-domain mask from the final iteration above.
    has_trial=((left[allowed,None]<edges[None,2:])&(right[allowed,None]>edges[None,:-2])).any(0)
    rank[~(valid&has_trial[:,None])]=np.inf
    i,j=np.unravel_index(np.argmin(rank),rank.shape)
    assert np.isfinite(rank[i,j])
    val_hit=dict(start_s=float(edges[i]),end_s=float(edges[i+2]),first_site=int(j),last_site=int(j+31),median_10s_count=float(med[j]),recorded_counts=group[i:i+2,j].tolist(),max_ratio=float(rank[i,j]))
    trial_count=int((allowed&(left<edges[i+2])&(right>edges[i])).sum())
    (HERE/(s['probe']+'-val-window.json')).write_text(json.dumps(dict(strongest=val_hit,overlapping_validation_windows=trial_count),indent=2))
    (HERE/(s['probe']+'-overlap.json')).write_text(json.dumps(dict(key=key,etag=etag,trial_ids=split,all_choice_windows_in_interval=int(overlap.sum())),indent=2))
if __name__=='__main__':
    with ThreadPoolExecutor(2) as ex:list(ex.map(run,HERE.glob('*-spikes.json')))
