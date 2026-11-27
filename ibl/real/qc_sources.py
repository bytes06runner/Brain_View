"""Fetch publisher QC, sync and channel annotations for probes in the measured sessions."""
import hashlib,json,xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import quote
import requests,h5py,numpy as np
from clean import CACHE,HERE
BASE="https://ibl-brain-wide-map-public.s3.amazonaws.com/"
def run(result):
    row=json.loads(result.read_text());eid=row['session']
    with h5py.File(CACHE/(eid+'.h5')) as f:
        mouse=str(f['subject'].attrs['id'])
        lab=str(f['device'].attrs['id']).split('_'+mouse+'_')[0]
        date=str(f['session'].attrs['recording_date']).split()[0]
        probes=f['probes/name'].asstr()[:]
    prefix=f'data/{lab}/Subjects/{mouse}/{date}/'
    resp=requests.get(BASE,params={'list-type':2,'prefix':prefix},timeout=60);resp.raise_for_status()
    root=ET.fromstring(resp.content)
    assert root.find('{*}IsTruncated').text=='false'
    records=[]; folder=CACHE/'qc'/eid;folder.mkdir(parents=True,exist_ok=True)
    for c in root.findall('{*}Contents'):
        key=c.find('{*}Key').text;name=key.split('/')[-1]
        if not any('/raw_ephys_data/'+p+'/' in key for p in probes):continue
        if not any(s in name for s in ['SaturationAP.samples','TimeRmsAP.rms','TimeRmsAP.timestamps','ephysChannels.labels','.sync.','.ap.']):continue
        if not name.endswith(('.npy','.pqt','.meta')):continue
        tag=c.find('{*}ETag').text
        url=BASE+quote(key);r=requests.get(url,headers={'If-Match':tag},timeout=90);r.raise_for_status()
        assert hashlib.md5(r.content).hexdigest()==tag.strip('"')
        (folder/name).write_bytes(r.content)
        records.append({'url':url,'file':name,'md5':tag.strip('"'),'bytes':len(r.content)})
    (result.parent/'qc_sources.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':
    import sys
    for p in sys.argv[1:]: run(Path(p))
