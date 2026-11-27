"""Compare the actual viewer's exported positions with the independent Allen annotation."""
import hashlib
import json
from pathlib import Path
import sys
import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / 'data/ibl'
sys.path.insert(0, str(CACHE/'atlas/deps'))
import nrrd

def verify():
    atlas_path = CACHE/'atlas/annotation_25.nrrd'
    volume, header = nrrd.read(str(atlas_path))
    assert np.array_equal(header['sizes'], [528,320,456])
    assert np.array_equal(header['space directions'], np.eye(3)*25)
    source = (HERE/'atlas-data.js').read_text()
    atlas = json.loads(source.removeprefix('const ATLAS=').removesuffix(';'))
    print('Annotation SHA256', hashlib.sha256(atlas_path.read_bytes()).hexdigest())
    for s in atlas['sessions']:
        coords = np.asarray(s['coords'], dtype=float)
        with h5py.File(CACHE/(s['session']+'.h5')) as f:
            np.testing.assert_array_equal(s['ids'], f['units/id'].asstr()[:])
            regions = np.abs(f['units/atlas_id'][:])
            has_site = np.column_stack([f['units/'+k][:] for k in 'xyz'])
        valid = np.all(np.isfinite(has_site), axis=1)
        assert np.array_equal(np.isfinite(coords).all(1), valid)
        np.testing.assert_allclose(coords[valid], has_site[valid]*1000, atol=.00005, rtol=0)
        ml, ap, dv = coords[valid].T*1000
        voxels = np.rint(np.stack([5400-ap, 332-dv, 5739+ml])/25).astype(int)
        assert ((voxels>=0) & (voxels<np.array(volume.shape)[:,None])).all()
        np.testing.assert_array_equal(volume[tuple(voxels)], regions[valid])
        print(s['subject'],int(valid.sum()),'localized units with matching structure IDs')

if __name__ == '__main__':
    verify()
