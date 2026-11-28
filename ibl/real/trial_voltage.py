"""Inspect raw AP samples across complete official validation choice windows."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import re
from urllib.parse import quote
import xml.etree.ElementTree as ET
import fsspec
import h5py
import numpy as np
import requests
from mtscomp import Reader
from clean import HERE, CACHE, INVENTORY

BASE = 'https://ibl-brain-wide-map-public.s3.amazonaws.com/'

def windows(probe, hit):
    size,key,etag = next(e for e in INVENTORY if Path(e[1]).stem == probe['session'])
    url = 'https://brain-wide-bench.s3.amazonaws.com/'+key
    with fsspec.open(url,'rb',block_size=131072,cache_type='blockcache',headers={'If-Match':etag}) as raw, h5py.File(raw) as f:
        table = f['task_aligned_intervals/choice']
        domain = f['ts1_val_domain']
        lo,hi = table['start'][:],table['end'][:]
        valid = ((lo[:,None]>=domain['start'][:]) & (hi[:,None]<=domain['end'][:])).any(1)
        overlap = (lo<hit['end_s']) & (hi>hit['start_s'])
        return [(int(i),float(a),float(b)) for i,a,b in zip(table['trial_index'][:][valid&overlap],lo[valid&overlap],hi[valid&overlap])],dict(key=key,etag=etag,size=size)

def probe_report(probe):
    pid = probe['probe']
    folder = CACHE/'candidates'/pid
    hit_doc = json.loads((HERE/(pid+'-val-window.json')).read_text())
    hit = hit_doc['strongest']
    trials,source = windows(probe,hit)
    assert len(trials)==hit_doc['overlapping_validation_windows']
    print(probe['subject'],'matched windows',trials,flush=True)
    prior = json.loads((HERE/(pid+'-val-voltage.json')).read_text())
    key = prior['key']
    prefix = key.rsplit('/',1)[0]+'/'
    response=requests.get(BASE,params={'list-type':2,'prefix':prefix},timeout=90)
    response.raise_for_status()
    root=ET.fromstring(response.content)
    assert root.find('{*}IsTruncated').text=='false'
    objects={c.find('{*}Key').text:(c.find('{*}ETag').text,int(c.find('{*}Size').text)) for c in root.findall('{*}Contents')}
    etag,size=objects[key]
    assert etag==prior['etag']
    meta_sources={}
    def sidecar(ext):
        k, = [k for k in objects if '.ap.' in k and k.endswith(ext)]
        p=folder/Path(k).name
        tag,sz=objects[k]
        if not p.is_file() or hashlib.md5(p.read_bytes()).hexdigest()!=tag.strip('"'):
            r=requests.get(BASE+quote(k),headers={'If-Match':tag},timeout=90);r.raise_for_status()
            assert len(r.content)==sz and hashlib.md5(r.content).hexdigest()==tag.strip('"')
            p.write_bytes(r.content)
        meta_sources[ext]=dict(key=k,etag=tag)
        return p.read_text()
    ch=json.loads(sidecar('.ch'))
    meta=dict(s.split('=',1) for s in sidecar('.meta').splitlines() if '=' in s)
    hz=float(meta['imSampRate'])
    n=int(meta['snsApLfSy'].split(',')[0]);assert meta['snsSaveChanSubset']=='all' or meta['snsSaveChanSubset'].startswith(f'0:{n-1},')
    assert hz==ch['sample_rate']
    sync_key,=[k for k in probe['objects'] if '.sync.' in k]
    sync_path=folder/Path(sync_key).name
    assert hashlib.md5(sync_path.read_bytes()).hexdigest()==probe['objects'][sync_key].strip('"')
    sync=np.load(sync_path)
    assert (np.diff(sync,axis=0)>0).all()
    channels=np.arange(hit['first_site'],hit['last_site']+1)
    others=np.setdiff1d(np.arange(n),channels)
    geom=meta.get('~snsShankMap')
    shank_map=[tuple(map(int,row.split(':'))) for row in re.findall(r'\(([^()]+)\)',geom or '')[1:]]
    ge=meta.get('~snsGeomMap')
    geometric_sites=[row.split(':') for row in re.findall(r'\(([^()]+)\)',ge or '')[1:]]
    if len(shank_map)==n:
        locations=[dict(raw_site=int(i),shank=shank_map[i][0],column=shank_map[i][1],row=shank_map[i][2],enabled=shank_map[i][3]) for i in channels]
    elif len(geometric_sites)==n:
        locations=[dict(raw_site=int(i),shank=int(geometric_sites[i][0]),x_um=float(geometric_sites[i][1]),z_um=float(geometric_sites[i][2]),enabled=int(geometric_sites[i][3])) for i in channels]
    else: raise ValueError('Cannot establish site geometry')
    slices={}
    all_chunks={}
    bounds=np.asarray(ch['chunk_bounds'])
    for trial,lo,hi in trials:
        assert sync[0,1]<=lo<hi<=sync[-1,1]
        first,last=np.ceil(np.interp([lo,hi],sync[:,1],sync[:,0])*hz).astype(int)
        assert bounds[0]<=first<last<=bounds[-1]
        pieces=[]
        for i in range(int(np.searchsorted(bounds,first,'right')-1),int(np.searchsorted(bounds,last-1,'right'))):
            a,b=ch['chunk_offsets'][i:i+2]
            all_chunks[i]=(a,b)
            pieces.append((i,max(first,bounds[i])-bounds[i],min(last,bounds[i+1])-bounds[i]))
        slices[trial]=(int(first),int(last),pieces)
    def chunk(i):
        a,b=all_chunks[i]
        p=folder/f'trial-ap-{i}.chunk'
        digest_path=p.with_suffix('.sha256')
        if not (p.is_file() and digest_path.is_file() and p.stat().st_size==b-a and hashlib.sha256(p.read_bytes()).hexdigest()==digest_path.read_text()):
            r=requests.get(BASE+quote(key),headers={'If-Match':etag,'Range':f'bytes={a}-{b-1}'},timeout=180);r.raise_for_status()
            assert r.status_code==206 and r.headers['ETag']==etag and r.headers['Content-Range']==f'bytes {a}-{b-1}/{size}' and len(r.content)==b-a
            tmp=p.with_suffix('.part');tmp.write_bytes(r.content);tmp.replace(p)
            digest_path.write_text(hashlib.sha256(r.content).hexdigest())
        return i,dict(chunk=i,bytes=[a,b],sha256=digest_path.read_text())
    with ThreadPoolExecutor(5) as pool:
        ledger=dict(pool.map(chunk,all_chunks))
    records=[]
    for trial,lo,hi in trials:
        first,last,pieces=slices[trial]
        parts=[]
        for i,a,b in pieces:
            p=folder/f'trial-ap-{i}.chunk'
            rd=Reader();rd.open(p,ch)
            try: parts.append(rd.read_chunk(i,0,p.stat().st_size)[a:b,:n].copy())
            finally: rd.close()
        v=np.concatenate(parts)
        assert len(v)==last-first and len(v)>=hz*.99 and len(v)<=hz*1.01
        g=v[:,channels]
        med=np.median(v,axis=0);mad=np.median(abs(v-med),axis=0)
        # Longest span of unchanging digitized voltage on each candidate site.
        longest=[]
        for col in g.T:
            edges=np.r_[0,np.flatnonzero(np.diff(col)!=0)+1,len(col)]
            longest.append(int(np.diff(edges).max()))
        # Envelope of all samples for paper plots; retain a short contiguous trace at native rate.
        idx=len(v)//2;length=int(round(.010*hz));site=int(channels[len(channels)//2])
        record=dict(trial=trial,start_s=lo,movement_onset_s=hi,first_sample=first,stop_sample=last,total_samples=len(v),
            chunk_indices=[i for i,_,_ in pieces],site_mad_adc=mad[channels].tolist(),
            group_median_mad_adc=float(np.median(mad[channels])),outside_median_mad_adc=float(np.median(mad[others])),
            site_longest_flat_samples=longest,fully_flat_sites=channels[np.array(longest)==len(v)].tolist(),
            trace=dict(raw_site=site,first_sample=first+idx,start_session_seconds=float(np.interp((first+idx)/hz,sync[:,0],sync[:,1])),adc_counts=v[idx:idx+length,site].tolist()))
        records.append(record)
    return dict(subject=probe['subject'],session=probe['session'],probe=pid,choice_source=source,raw_key=key,raw_etag=etag,
        sidecars=meta_sources,sync_key=sync_key,sync_etag=probe['objects'][sync_key],sample_rate_hz=hz,
        physical_sites=locations,chunks=list(ledger.values()),trials=records)

if __name__=='__main__':
    probes=json.loads((HERE/'candidate_probes.json').read_text())['flagged']
    with ThreadPoolExecutor(2) as pool: results=list(pool.map(probe_report,probes))
    (HERE/'trial_voltage.json').write_text(json.dumps(results,indent=2)+'\n')
