"""Compare the actual viewer's exported positions with the independent Allen annotation."""
import base64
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
            t = f['task_aligned_intervals/choice']
            table = dict(zip(t['trial_index'][:], zip(t['start'][:],t['end'][:])))
            timestamps = f['spikes/timestamps'][:]
            assignments = f['spikes/unit_index'][:]
            total = 0
            for trial in s['trials']:
                lo, hi = table[trial['id']]
                assert abs(hi-trial['onset']) < 1e-8
                a, b = np.searchsorted(timestamps,[lo,hi])
                events = np.frombuffer(base64.b64decode(trial['t']), '<u4')
                units = np.frombuffer(base64.b64decode(trial['u']), '<u2')
                np.testing.assert_array_equal(units, assignments[a:b])
                np.testing.assert_allclose(events, (timestamps[a:b]-lo)*1e6, atol=.500001, rtol=0)
                total += len(events)
            exported = np.frombuffer(base64.b64decode(s['wave']), '<f4').reshape(len(coords), -1)
            for i, row in enumerate(f['units/wf_template']):
                finite = np.isfinite(row).all(axis=1)
                assert s['valid'][i] == bool(finite.any())
                if finite.any():
                    candidates = row[finite]
                    best = np.argmax(candidates.max(axis=1)-candidates.min(axis=1))
                    np.testing.assert_array_equal(exported[i], candidates[best])
            print(s['subject'], total, 'source events verified across',len(s['trials']),'trials')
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
