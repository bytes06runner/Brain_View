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

PARTNER_SOURCE = SOURCE.rsplit('/', 1)[0]+'/864691135964837066_586130.h5'
PARTNER_DIGEST = '1605e97b281dc47a29c4d8f39f46fc4e09be7a8805f70d3a6625ba18137227d5'

def fetch(source, digest):
    path = HERE.parents[1]/'data/microns'/source.rsplit('/', 1)[1]
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        tmp = path.with_suffix('.partial')
        urllib.request.urlretrieve(source,tmp)
        if hashlib.sha256(tmp.read_bytes()).hexdigest()!=digest:
            raise IOError('Meshwork checksum mismatch')
        tmp.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise IOError('Meshwork checksum mismatch')
    return path

def build():
    with h5py.File(fetch(SOURCE, DIGEST)) as f:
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
    with h5py.File(fetch(PARTNER_SOURCE, PARTNER_DIGEST)) as f:
        partner=str(f.attrs['seg_id'])
        # Match both independently stored sides of each contact, including all three positions.
        shared={r[0]:r for r in contacts if r[2]==partner}
        matched=set()
        for side, other, kind in [('pre','post','input'),('post','pre','output')]:
            table=json.loads(f['annotations/'+side+'_syn/data'][()])
            for i, synapse in table['id'].items():
                if int(table[other+'_pt_root_id'][i])!=seg:
                    continue
                assert str(table[side+'_pt_root_id'][i])==partner
                row=shared[str(synapse)]
                assert row[1]==kind
                for j,k in enumerate(('ctr','pre','post'),3):
                    np.testing.assert_array_equal(row[j], np.array(table[k+'_pt_position'][i])*f.attrs['voxel_resolution'].ravel())
                matched.add(str(synapse))
        assert matched and matched==shared.keys()
        data['partner']=dict(cell=partner,source=PARTNER_SOURCE,sha256=PARTNER_DIGEST,
                             vertices=f['skeleton/vertices'][:].tolist(),edges=f['skeleton/edges'][:].tolist(),
                             shared=sorted(matched))
    (HERE/'cell-data.js').write_text('const CELL='+json.dumps(data,separators=(',',':'),allow_nan=False)+';')
    print(len(vertices),'vertices,',len(edges),'edges,',len(contacts),'contact records')

if __name__=='__main__':
    build()
