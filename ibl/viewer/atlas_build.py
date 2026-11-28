"""Build offline viewer data from verified IBL recordings and Allen CCF meshes."""
from pathlib import Path
import base64, hashlib, json, sys, urllib.request
import numpy as np
import pandas as pd
import h5py

HERE = Path(__file__).resolve().parent
REAL = HERE.parent / 'real'
CACHE = HERE.parents[1] / 'data/ibl'
ATLAS = CACHE / 'atlas'
sys.path.insert(0, str(ATLAS / 'deps'))
import fast_simplification

def encode(a, dtype):
    return base64.b64encode(np.asarray(a, dtype=dtype).tobytes()).decode()

MESH_DIGESTS = {
    507: 'f64ca8f119a5c7e69f8b324b8686ddfd12229760b458a3c22c3880ef182ee8ea',
    669: '7877d28ecd0db9888f9f3b70cfc7537becffb86bafe6f52dd65dd5a9effb6c69',
    453: '1067f02d47c0f4fb6b7e4e21656dc2bdc7601048d152d08c0370f741bbfe3c14',
    997: '400100fd2e162f864b928a01fbcfbdcf34aa1a47bdde11f042be2442c77951eb',
    512: '9ae2c78e7c9746ac8116dac82f41ac2d74bb70d71b0c46445094020064f5a77f',
    1089: '2168fbfc561777e49aad6cac04e8c9b0ad155465b2026315c26b490f2e6c47ef'
}

def meshes():
    result = []
    for name, atlas_id, count in [('root',997,7500), ('cerebellum',512,3200), ('hippocampal formation',1089,1300), ('main olfactory bulb',507,1200), ('visual areas',669,1900), ('somatosensory areas',453,1700)]:
        path = ATLAS / (name + '.obj')
        url = f'https://download.alleninstitute.org/informatics-archive/current-release/mouse_ccf/annotation/ccf_2017/structure_meshes/{atlas_id}.obj'
        if not path.exists():
            urllib.request.urlretrieve(url, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != MESH_DIGESTS[atlas_id]:
            raise ValueError(f'Unexpected CCF mesh digest for {path}')
        v, f = [], []
        for line in path.read_text().splitlines():
            if line.startswith('v '): v.append(list(map(float,line.split()[1:])))
            if line.startswith('f '): f.append([int(x.split('/')[0])-1 for x in line.split()[1:]])
        p, faces = fast_simplification.simplify(np.array(v), np.array(f), target_count=min(len(f),count))
        ap,dv,ml = p.T
        xyz = np.column_stack((ml-5739,5400-ap,332-dv))/1000
        result.append(dict(name=name, url=url, sha256=digest,v=xyz.round(3).tolist(),f=faces.tolist()))
    return result

def region_names():
    path = ATLAS / 'structures.json'
    if not path.exists():
        urllib.request.urlretrieve('https://api.brain-map.org/api/v2/structure_graph_download/1.json', path)
    nodes = list(json.loads(path.read_text())['msg'])
    names = {}
    while nodes:
        node = nodes.pop()
        names[node['acronym']] = node['name']
        nodes.extend(node['children'])
    return names

def recording(item):
    eid = item['session']
    trials = []
    with h5py.File(CACHE / (eid+'.h5')) as f:
        u = f['units']
        xyz = np.column_stack([u[k][:] for k in 'xyz'])*1000
        coords = [p.round(4).tolist() if np.isfinite(p).all() else None for p in xyz]
        wf = u['wf_template'][:]
        span = np.ptp(wf,axis=2)
        chan = np.where(np.isfinite(span),span,-np.inf).argmax(axis=1)
        traces = wf[np.arange(len(wf)),chan]
        valid = np.isfinite(traces).all(axis=1)
        ticks = f['spikes/timestamps'][:]
        units = f['spikes/unit_index'][:]
        for row in pd.read_csv(REAL/eid/'predictions.csv').query("method == 'selected'").itertuples():
            a,b = np.searchsorted(ticks,[row.start,row.movement_onset])
            trials.append(dict(id=row.trial,onset=row.movement_onset,p=row.p1,choice=row.choice,
                t=encode(np.rint((ticks[a:b]-row.start)*1e6),'<u4'),u=encode(units[a:b],'<u2')))
        return dict(subject=item['subject'],session=eid,coords=coords,region=u['acronym'].asstr()[:].tolist(),
            ids=u['id'].asstr()[:].tolist(),wave=encode(np.where(valid[:,None],traces,0),'<f4'),valid=valid.tolist(),trials=trials)

if __name__=='__main__':
    ATLAS.mkdir(parents=True,exist_ok=True)
    cohort = json.loads((REAL/'warnings.json').read_text())
    for _, key, _ in json.loads((HERE.parent/'reliability/selected.json').read_text()):
        cohort.append(json.loads((REAL/Path(key).stem/'results.json').read_text()))
    followup = [json.loads((HERE.parent/'reliability'/(Path(key).stem+'.json')).read_text())
                for _, key, _ in json.loads((HERE.parent/'reliability/selected.json').read_text())]
    data = dict(mesh=meshes(), names=region_names(), followup=followup, sessions=[recording(i) for i in cohort])
    tmp = HERE/'atlas-data.js.partial'
    tmp.write_text('const ATLAS='+json.dumps(data,separators=(',',':'),allow_nan=False)+';')
    tmp.replace(HERE/'atlas-data.js')
