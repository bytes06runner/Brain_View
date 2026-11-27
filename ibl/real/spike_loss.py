"""Localize sustained changes in actual sorted spike trains on provider-flagged probes."""
import hashlib,json,xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
from pathlib import Path
import numpy as np,requests
from clean import CACHE,HERE
BASE='https://ibl-brain-wide-map-public.s3.amazonaws.com/'
def download(key,size,tag,folder):
    path=folder/Path(key).name
    step=8*1024**2
    def block(i):
        lo=i*step; hi=min(size,lo+step)-1
        headers={'If-Match':tag,'Range':f'bytes={lo}-{hi}'}
        r=requests.get(BASE+quote(key),headers=headers,timeout=120);r.raise_for_status()
        assert r.status_code==206 and r.headers['ETag']==tag and r.headers['Content-Range']==f'bytes {lo}-{hi}/{size}' and len(r.content)==hi-lo+1
        return r.content
    with ThreadPoolExecutor(8) as ex,path.with_suffix('.part').open('wb') as out:
        for buf in ex.map(block,range((size+step-1)//step)):out.write(buf)
    path.with_suffix('.part').replace(path)
    return path
def run(probe):
    prefix=probe['available'][0].split('/raw_ephys_data/')[0]+'/alf/'+probe['probe_name']+'/pykilosort/'
    res=requests.get(BASE,params={'list-type':2,'prefix':prefix});res.raise_for_status()
    root=ET.fromstring(res.content);assert root.find('{*}IsTruncated').text=='false'
    objs=[(c.find('{*}Key').text,int(c.find('{*}Size').text),c.find('{*}ETag').text) for c in root.findall('{*}Contents')]
    dest=CACHE/'candidates'/probe['probe'];d={};sources=[]
    for name in ['channels.rawInd','clusters.channels','spikes.times','spikes.clusters']:
        entry,=[obj for obj in objs if obj[0].removeprefix(prefix).startswith(name+'.') and obj[0].endswith('.npy')]
        path=download(*entry,dest)
        with path.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
        sources.append({'key':entry[0],'size':entry[1],'etag':entry[2],'sha256':sha})
        d[name]=np.load(path,mmap_mode='r').reshape(-1)
    ts=d['spikes.times'];cls=d['spikes.clusters'];ch=d['clusters.channels'];raw=d['channels.rawInd']
    assert len(ts)==len(cls) and min(cls)>=0 and max(cls)<len(ch) and ch.min()>=0 and ch.max()<len(raw)
    edges=np.arange(np.ceil(ts[0]/10)*10,np.floor(ts[-1]/10)*10+.01,10)
    ix=np.searchsorted(ts,edges)
    counts=np.stack([np.bincount(raw[ch[cls[a:b]]].astype(int),minlength=int(raw.max())+1) for a,b in zip(ix[:-1],ix[1:])])
    width=32
    group=np.lib.stride_tricks.sliding_window_view(counts,width,axis=1).sum(-1)
    other=counts.sum(1)[:,None]-group
    med=np.median(group,axis=0);bg=np.median(other,axis=0)
    ratio=group/np.maximum(med,1)
    sustained=np.maximum(ratio[:-1],ratio[1:])
    ok=(med>=100)&(np.minimum(other[:-1],other[1:])>=.5*bg)&(bg>0)
    sustained[~ok]=np.inf
    i,j=np.unravel_index(np.argmin(sustained),sustained.shape)
    active=np.flatnonzero(np.isfinite(sustained).any(1))
    np.savez_compressed(dest/'counts.npz',counts=counts,edges=edges)
    result=dict(session=probe['session'],subject=probe['subject'],probe=probe['probe'],spike_count=len(ts),tested_time_pairs=len(active),windows_below_20pct=int((sustained<.2).any(1).sum()),strongest=dict(start_s=float(edges[i]),end_s=float(edges[i+2]),first_site=int(j),last_site=int(j+width-1),median_10s_count=float(med[j]),recorded_counts=group[i:i+2,j].tolist(),outside_counts=other[i:i+2,j].tolist(),max_ratio=float(sustained[i,j])),sources=sources)
    (HERE/(probe['probe']+'-spikes.json')).write_text(json.dumps(result,indent=2))
    print(probe['subject'],result['strongest'],flush=True)
if __name__=='__main__':
    probes=json.loads((HERE/'candidate_probes.json').read_text())['flagged']
    with ThreadPoolExecutor(2) as ex:list(ex.map(run,probes))
