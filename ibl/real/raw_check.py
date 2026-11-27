"""Inspect a small set of actual AP voltage chunks from benchmark trial times."""
from pathlib import Path
import json,hashlib, requests
from urllib.parse import urlparse,unquote,quote
import xml.etree.ElementTree as ET
import numpy as np,pandas as pd
from mtscomp import Reader
from clean import CACHE,HERE
BASE='https://ibl-brain-wide-map-public.s3.amazonaws.com/'
def check(folder):
    sources=json.loads((folder/'qc_sources.json').read_text())
    trials=pd.read_csv(folder/'observed_qc.csv')
    results=[]
    for m in [r for r in sources if r['file'].endswith('.meta')]:
        prefix=unquote(urlparse(m['url']).path.lstrip('/')).rsplit('/',1)[0]+'/'
        r=requests.get(BASE,params={'list-type':2,'prefix':prefix},timeout=45);r.raise_for_status()
        entries={x.find('{*}Key').text:x.find('{*}ETag').text for x in ET.fromstring(r.content).findall('{*}Contents')}
        def pick(ext):return next(k for k in entries if '.ap.' in k and k.endswith(ext))
        def get(key,byte_range=None):
            headers={'If-Match':entries[key]}
            if byte_range:headers['Range']=f'bytes={byte_range[0]}-{byte_range[1]-1}'
            r=requests.get(BASE+quote(key),headers=headers,timeout=120);r.raise_for_status()
            assert r.headers['ETag']==entries[key]
            if byte_range:assert r.status_code==206 and len(r.content)==byte_range[1]-byte_range[0]
            else:assert hashlib.md5(r.content).hexdigest()==entries[key].strip('"')
            return r.content
        ch,cbin=pick('.ch'),pick('.cbin')
        hdr=json.loads(get(ch))
        local=CACHE/'qc'/folder.name
        meta=dict(v.split('=',1) for v in (local/m['file']).read_text().splitlines() if '=' in v)
        n_ap=int(meta['snsApLfSy'].split(',')[0]); hz=float(meta['imSampRate'])
        sync_name=next(x['file'] for x in sources if x['url'].rsplit('/',1)[0]==m['url'].rsplit('/',1)[0] and '.sync.' in x['file'])
        sync=np.load(local/sync_name)
        seen=set()
        for flagged,group in trials.dropna(subset=['any_probe_saturation_in_1s']).groupby('any_probe_saturation_in_1s'):
            for j in sorted(set([0,len(group)//2,len(group)-1])):
                row=group.iloc[j];tm=(row.start+row.movement_onset)/2
                assert sync[0,1]<=tm<=sync[-1,1]
                sample=int(np.interp(tm,sync[:,1],sync[:,0])*hz)
                idx=int(np.searchsorted(hdr['chunk_bounds'],sample,side='right')-1)
                if idx in seen:continue
                seen.add(idx)
                a,b=hdr['chunk_offsets'][idx:idx+2]
                chunk=get(cbin,(a,b))
                path=local/(m['file']+f'.{idx}.chunk');path.write_bytes(chunk)
                rd=Reader();rd.open(path,hdr)
                try: v=rd.read_chunk(idx,0,len(chunk))[:,:n_ap]
                finally: rd.close()
                flat=np.all(v==v[0],axis=0)
                flat_ids=np.flatnonzero(flat)
                runs=np.split(flat_ids,np.flatnonzero(np.diff(flat_ids)!=1)+1)
                results.append(dict(trial=int(row.trial),probe=prefix,window_saturation=bool(flagged),chunk=idx,seconds=len(v)/hz,sites=n_ap,flat_sites=flat_ids.tolist(),largest_adjacent_run=max(map(len,runs)),key=cbin,etag=entries[cbin],byte_range=[a,b],sha256=hashlib.sha256(chunk).hexdigest()))
    (folder/'raw_check.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':
    import sys
    for f in sys.argv[1:]:check(Path(f))
