"""Extend the time-resolved AP attenuation screen to every evaluation insertion."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import xml.etree.ElementTree as ET
from urllib.parse import quote
import numpy as np
import pandas as pd
import requests
from clean import CACHE, HERE, INVENTORY

BASE='https://ibl-brain-wide-map-public.s3.amazonaws.com/'

def inspect(row):
    result=dict(probe=row.probe_id,session=row.eid,subject=row.subject_id)
    if pd.isna(row.date):return dict(**result,status='missing release path')
    prefix=f'data/{row.lab}/Subjects/{row.subject_id}/{row.date}/{int(row.session_number):03d}/raw_ephys_data/{row.probe_name}/'
    response=requests.get(BASE,params={'list-type':2,'prefix':prefix},timeout=90)
    response.raise_for_status()
    root=ET.fromstring(response.content)
    assert root.find('{*}IsTruncated').text=='false'
    objects={c.find('{*}Key').text:c.find('{*}ETag').text for c in root.findall('{*}Contents')}
    sources=[]
    folder=CACHE/'eval_ap_qc'/row.probe_id
    folder.mkdir(parents=True,exist_ok=True)
    def get(term):
        keys=[k for k in objects if term in k and k.endswith('.npy')]
        if not keys:return None
        key,=keys
        tag=objects[key];path=folder/Path(key).name
        if not path.is_file() or hashlib.md5(path.read_bytes()).hexdigest()!=tag.strip('"'):
            r=requests.get(BASE+quote(key),headers={'If-Match':tag},timeout=90);r.raise_for_status()
            assert hashlib.md5(r.content).hexdigest()==tag.strip('"')
            tmp=path.with_suffix('.tmp');tmp.write_bytes(r.content);tmp.replace(path)
        sources.append(dict(key=key,etag=tag))
        return np.load(path)
    x=get('TimeRmsAP.rms.')
    if x is None:return dict(**result,status='missing AP RMS')
    ts=get('TimeRmsAP.timestamps.')
    if ts is None:return dict(**result,status='missing timestamps',sources=sources)
    ts=ts.ravel()
    labels=get('ephysChannels.labels.')
    if labels is None:
        metas=[k for k in objects if '.ap.' in k and k.endswith('.meta')]
        if len(metas)!=1:return dict(**result,status='missing channel inventory',sources=sources)
        key,=metas
        tag=objects[key]
        response=requests.get(BASE+quote(key),headers={'If-Match':tag},timeout=90)
        response.raise_for_status()
        assert hashlib.md5(response.content).hexdigest()==tag.strip('"')
        fields=dict(line.split('=',1) for line in response.text.splitlines() if '=' in line)
        n=int(fields['snsApLfSy'].split(',')[0])
        assert fields['snsSaveChanSubset']=='all' or fields['snsSaveChanSubset'].startswith(f'0:{n-1},')
        (folder/Path(key).name).write_bytes(response.content)
        sources.append(dict(key=key,etag=tag))
    else:
        n=labels.size
    assert x.shape[0]==len(ts) and x.shape[1] in (n,n+1) and (np.diff(ts)>0).all()
    x=x[:,:n]
    baseline=np.median(x,axis=0)
    # Mask channels whose denominator is undefined, preserving their location in the array.
    q=np.divide(x,baseline,out=np.full(x.shape,np.nan,dtype=float),where=baseline>0)
    g=np.nanmedian(q,axis=1)
    w=np.lib.stride_tricks.sliding_window_view(np.maximum(q[:-1],q[1:]),32,axis=1).max(-1)
    w[(np.minimum(g[:-1],g[1:])<=.5) | ~np.isfinite(g[:-1]) | ~np.isfinite(g[1:])]=np.nan
    where=np.argwhere(w<.2)
    rows=[dict(time_s=float(ts[i]),next_s=float(ts[i+1]),first_site=int(j),max_ratio=float(w[i,j])) for i,j in where]
    return dict(**result,status='screened',sources=sources,n_sites=n,n_windows=len(ts),median_spacing_s=float(np.median(np.diff(ts))),
                n_unusable_baselines=int((~np.isfinite(baseline)|(baseline<=0)).sum()),admissible_site_time_pairs=int(np.isfinite(w).sum()),
                best=float(np.nanmin(w)) if np.isfinite(w).any() else None,candidates=rows,clock_available=any('ephysData' in s and '.sync.' in s for s in objects))
if __name__=='__main__':
    qc=pd.read_csv(CACHE/'upstream/ibl_brain_wide_bench_2026/data/bwm_qc.csv')
    cohort=qc[qc.eid.isin({Path(key).stem for _,key,_ in INVENTORY})]
    release=pd.read_csv(CACHE/'bwm_release.csv')[['pid','date','session_number']]
    cohort=cohort.merge(release,left_on='probe_id',right_on='pid',how='left',validate='one_to_one')
    with ThreadPoolExecutor(8) as pool: rows=list(pool.map(inspect,cohort.itertuples()))
    (HERE/'eval_attenuation.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    print(pd.Series([s['status'] for s in rows]).value_counts().to_dict(),sum(len(s.get('candidates',[])) for s in rows))
