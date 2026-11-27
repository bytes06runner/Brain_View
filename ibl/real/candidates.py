"""Find actual loss-of-spikes annotations and audit per-probe published quality labels."""
import io,json,hashlib,xml.etree.ElementTree as ET
from urllib.parse import quote
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd,requests
from clean import CACHE,HERE,INVENTORY,Path
BASE='https://ibl-brain-wide-map-public.s3.amazonaws.com/'
def inspect(row):
    prefix=f"data/{row.lab}/Subjects/{row.subject}/{row.date}/{int(row.session_number):03d}/"
    res=requests.get(BASE,params={'list-type':2,'prefix':prefix},timeout=40);res.raise_for_status()
    root=ET.fromstring(res.content)
    assert root.find('{*}IsTruncated').text=='false'
    objects={c.find('{*}Key').text:c.find('{*}ETag').text for c in root.findall('{*}Contents')}
    keys=[k for k in objects if '/raw_ephys_data/'+row.probe_name+'/' in k]
    keep=[k for k in keys if '_ephysChannels.labels.' in k or 'TimeRmsAP' in k or 'TimeRmsLF.' in k or '.sync.' in k and 'ephysData' in k]
    path=CACHE/'candidates'/row.pid;path.mkdir(parents=True,exist_ok=True)
    saved={}
    for k in keep:
        resp=requests.get(BASE+quote(k),headers={'If-Match':objects[k]},timeout=90);resp.raise_for_status()
        assert hashlib.md5(resp.content).hexdigest()==objects[k].strip('"')
        fn=path/Path(k).name;fn.write_bytes(resp.content);saved[k]=objects[k]
    labs=next((np.load(path/Path(k).name).ravel() for k in keep if '_ephysChannels.labels.' in k),None)
    stat={} if labs is None else dict(zip(*[v.tolist() for v in np.unique(labs,return_counts=True)]))
    rec=dict(session=row.eid,probe=row.pid,probe_name=row.probe_name,subject=row.subject,channel_labels=stat,objects=saved,available=[k for k in keys if '.ap.' in k or 'SaturationAP' in k])
    return rec
def main():
    q=pd.read_csv(CACHE/'upstream/ibl_brain_wide_bench_2026/data/bwm_qc.csv')
    release=pd.read_csv(CACHE/'bwm_release.csv')
    eids={Path(r[1]).stem for r in INVENTORY}
    subset=q[q.eid.isin(eids)]
    candidates=subset[subset.neural_loss_of_spikes].merge(release,on=['eid','probe_name','lab'],validate='one_to_one')
    assert set(candidates.pid)==set(subset.loc[subset.neural_loss_of_spikes,'probe_id'])
    with ThreadPoolExecutor(2) as ex: probes=list(ex.map(inspect,candidates.itertuples()))
    (HERE/'candidate_probes.json').write_text(json.dumps(dict(total=len(q),full_loss_flags=int(q.neural_loss_of_spikes.sum()),eval_probes=len(subset),eval_sessions=len(eids),flagged=probes),indent=2))
if __name__=='__main__': main()
