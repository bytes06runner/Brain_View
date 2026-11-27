"""Check original AP voltage around the strongest observed spike-loss interval per flagged probe."""
import json,hashlib,xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
import numpy as np,requests
from mtscomp import Reader
from clean import CACHE,HERE,Path
BASE='https://ibl-brain-wide-map-public.s3.amazonaws.com/'
def run(probe, validation=False):
    source=json.loads((HERE/(probe['probe']+('-val-window.json' if validation else '-spikes.json'))).read_text())
    hit=source['strongest'];folder=CACHE/'candidates'/probe['probe'];sync=np.load(next(folder.glob('*ephysData*.sync.*')))
    prefix=probe['available'][0].rsplit('/',1)[0]+'/'
    res=requests.get(BASE,params={'list-type':2,'prefix':prefix},timeout=40);res.raise_for_status()
    meta={c.find('{*}Key').text:c.find('{*}ETag').text for c in ET.fromstring(res.content).findall('{*}Contents')}
    def pick(ext):return next(k for k in meta if '.ap.' in k and k.endswith(ext))
    def get(k,rng=None):
        headers={'If-Match':meta[k]}
        if rng:headers['Range']=f'bytes={rng[0]}-{rng[1]-1}'
        r=requests.get(BASE+quote(k),headers=headers,timeout=120);r.raise_for_status()
        assert r.headers['ETag']==meta[k]
        if rng:assert r.status_code==206 and len(r.content)==rng[1]-rng[0]
        else:assert hashlib.md5(r.content).hexdigest()==meta[k].strip('"')
        return r.content
    h=json.loads(get(pick('.ch')));cbin=pick('.cbin')
    fields=dict(k.split('=',1) for k in get(pick('.meta')).decode().splitlines() if '=' in k)
    n=int(fields['snsApLfSy'].split(',')[0]);assert fields['snsSaveChanSubset'].startswith(f'0:{n-1},') or fields['snsSaveChanSubset']=='all'
    first,last=hit['first_site'],hit['last_site']
    samples=[('before',hit['start_s']-5),('during1',hit['start_s']+5),('during2',hit['end_s']-5),('after',hit['end_s']+5)]
    def check(sample):
        label,tm=sample
        if tm<sync[0,1] or tm>sync[-1,1]:return {'when':label,'missing':'outside synchronized clock'}
        st=np.interp(tm,sync[:,1],sync[:,0])*h['sample_rate']
        i=int(np.searchsorted(h['chunk_bounds'],st,side='right')-1)
        if not 0<=i<len(h['chunk_offsets'])-1:return {'when':label,'missing':'outside raw file'}
        a,b=h['chunk_offsets'][i:i+2];buf=get(cbin,(a,b));file=folder/f'ap-{i}.chunk';file.write_bytes(buf)
        rd=Reader();rd.open(file,h)
        try: x=rd.read_chunk(i,0,len(buf))[:,:n]
        finally:rd.close()
        # Per-channel raw voltage variability in ADC counts, robust to isolated clipped samples.
        mad=np.median(np.abs(x-np.median(x,axis=0)),axis=0)
        return dict(when=label,session_seconds=tm,chunk=i,bytes=[a,b],sha256=hashlib.sha256(buf).hexdigest(),flat_in_group=int(np.all(x[:,first:last+1]==x[0,first:last+1],axis=0).sum()),sites_in_group=last-first+1,group_median_mad_adc=float(np.median(mad[first:last+1])),outside_median_mad_adc=float(np.median(np.r_[mad[:first],mad[last+1:]])))
    with ThreadPoolExecutor(4) as ex: records=list(ex.map(check,samples))
    (HERE/(probe['probe']+('-val-voltage.json' if validation else '-voltage.json'))).write_text(json.dumps(dict(key=cbin,etag=meta[cbin],records=records),indent=2))
if __name__=='__main__':
    probes=json.loads((HERE/'candidate_probes.json').read_text())['flagged']
    with ThreadPoolExecutor(2) as ex:list(ex.map(run,probes))
