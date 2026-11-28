"""Export the complete skeleton and annotated contacts of one versioned MICrONS cell."""
import hashlib
import json
from pathlib import Path
import urllib.request

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = 'https://bossdb-open-data.s3.amazonaws.com/iarpa_microns/minnie/minnie65/skeletons/v661/meshworks/864691134884752122_612904.h5'
DIGEST = '290ecd8c2e3b45fc504f360019cff982ae96fec04d2364d9da9efc433994b12f'

def build():
    path = HERE.parents[1]/'data/microns'/SOURCE.rsplit('/', 1)[1]
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        tmp = path.with_suffix('.partial')
        urllib.request.urlretrieve(SOURCE,tmp)
        if hashlib.sha256(tmp.read_bytes()).hexdigest()!=DIGEST:
            raise IOError('Meshwork checksum mismatch')
        tmp.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=DIGEST:
        raise IOError('Meshwork checksum mismatch')
    with h5py.File(path) as f:
        seg = int(f.attrs['seg_id'])
        voxel = np.asarray(f.attrs['voxel_resolution']).ravel()
        vertices = f['skeleton/vertices'][:]
        edges = f['skeleton/edges'][:]
        assert np.isfinite(vertices).all() and edges.min()>=0 and edges.max()<len(vertices)
        soma = json.loads(f['annotations/soma_row/data'][()])['pt_position']['0']
        contacts = []
        for kind,side,other in [('input','post','pre'),('output','pre','post')]:
            table=json.loads(f['annotations/'+side+'_syn/data'][()])
            for i, synapse in table['id'].items():
                assert table[side+'_pt_root_id'][i]==seg
                xyz=(np.array(table['ctr_pt_position'][i])*voxel).tolist()
                endpoints=[(np.array(table[s+'_pt_position'][i])*voxel).tolist() for s in ('pre','post')]
                contacts.append([str(synapse),kind,str(table[other+'_pt_root_id'][i]),xyz,*endpoints])
        data=dict(cell=str(seg),source=SOURCE,sha256=DIGEST,units='nm',soma=(soma*voxel).tolist(),
                  vertices=vertices.tolist(),edges=edges.tolist(),contacts=contacts)
        assert all(len(r[3])==3 for r in contacts)
    (HERE/'cell-data.js').write_text('const CELL='+json.dumps(data,separators=(',',':'),allow_nan=False)+';')
    print(len(vertices),'vertices,',len(edges),'edges,',len(contacts),'contact records')

if __name__=='__main__':
    build()
