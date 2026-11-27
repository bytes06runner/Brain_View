"""Triage the full published loss-of-spikes cohort using static AP channel QC."""
from concurrent.futures import ThreadPoolExecutor
import hashlib,io,json
import numpy as np,pandas as pd,requests
import xml.etree.ElementTree as ET
from urllib.parse import quote
from clean import CACHE,HERE
BASE='https://ibl-brain-wide-map-public.s3.amazonaws.com/'
def inspect(d):
    info=dict(session=d.eid,probe=d.probe_id,subject=d.subject_id)
    if pd.isna(d.date):return dict(**info,status='missing release path')
    prefix=f'data/{d.lab}/Subjects/{d.subject_id}/{d.date}/{int(d.session_number):03d}/raw_ephys_data/{d.probe_name}/_iblqc_ephysChannels.labels.'
    r=requests.get(BASE,params={'list-type':2,'prefix':prefix},timeout=45);r.raise_for_status()
    found=ET.fromstring(r.content).findall('{*}Contents')
    if len(found)!=1:return dict(**info,status=f'{len(found)} label objects')
    key=found[0].find('{*}Key').text;tag=found[0].find('{*}ETag').text
    obj=requests.get(BASE+quote(key),headers={'If-Match':tag},timeout=45);obj.raise_for_status()
    assert hashlib.md5(obj.content).hexdigest()==tag.strip('"')
    dest=CACHE/'static_qc';dest.mkdir(exist_ok=True)
    (dest/(d.probe_id+'.npy')).write_bytes(obj.content)
    labels=np.load(io.BytesIO(obj.content)).ravel()
    indices=np.flatnonzero(labels==1)
    runs=np.split(indices,np.flatnonzero(np.diff(indices)!=1)+1)
    return dict(**info,status='read',key=key,etag=tag,n=len(labels),qc_code_one=len(indices),max_consecutive_code_one=max(map(len,runs)))
def main():
    q=pd.read_csv(CACHE/'upstream/ibl_brain_wide_bench_2026/data/bwm_qc.csv')
    rel=pd.read_csv(CACHE/'bwm_release.csv')
    selected=q[q.neural_loss_of_spikes].merge(rel[['pid','date','session_number']],how='left',left_on='probe_id',right_on='pid',validate='one_to_one')
    with ThreadPoolExecutor(8) as ex: records=list(ex.map(inspect,selected.itertuples()))
    pd.DataFrame(records).to_csv(HERE/'static_label_screen.csv',index=False)
if __name__=='__main__':main()
