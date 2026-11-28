"""Read FALCON NWB files with h5py and bin threshold crossings exactly as the FALCON reference loader does.

Each bin ends at its behavioral timestamp and spans the preceding 20 ms (half-open [t-0.02, t)).
Returns real recorded data only; no resampling or synthetic values.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import re
import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BIN = 0.02


@dataclass
class Block:
    dataset: str      # 'h1' (human) or 'm1' (monkey)
    split: str        # 'held-in-calib', 'held-in-minival', 'held-out-calib'
    day: str          # recording date as released (H1 dates are de-identified by the publisher)
    name: str         # file stem
    spikes: np.ndarray  # (bins, channels) uint16 counts
    target: np.ndarray  # (bins, dims) float64 behavior (H1 velocity, M1 EMG)
    mask: np.ndarray    # (bins,) bool FALCON eval_mask
    times: np.ndarray   # (bins,) bin end time in s


def _units(f):
    st = f['units/spike_times'][:]
    idx = f['units/spike_times_index'][:]
    starts = np.r_[0, idx[:-1]]
    # M1 stores unsorted spike times on ~half its channels (amendment 1); binning by searchsorted needs sorted input.
    return [np.sort(st[a:b]) for a, b in zip(starts, idx)]


def _bin(trains, ends):
    out = np.zeros((len(ends), len(trains)), dtype=np.uint16)
    lo = ends - BIN
    for c, s in enumerate(trains):
        out[:, c] = np.searchsorted(s, ends, side='left') - np.searchsorted(s, lo, side='left')
    return out


def load(path, dataset):
    path = Path(path)
    split = path.parent.name.split('-', 1)[1].replace('HumanPitt-', '').replace('MonkeyL-', '')
    with h5py.File(path, 'r') as f:
        trains = _units(f)
        if dataset == 'h1':
            g = f['acquisition/OpenLoopKinematicsVelocity']
            target = g['data'][:].astype(np.float64)
            t0 = float(f['acquisition/OpenLoopKinematics/starting_time'][()])
            rate = float(f['acquisition/OpenLoopKinematics/starting_time'].attrs['rate'])
            times = t0 + np.arange(len(target)) * rate
            day = re.search(r'ses-(\d{8})', path.name).group(1)
        elif dataset == 'm1':
            emg = f['acquisition/preprocessed_emg']
            muscles = sorted(emg.keys())
            target = np.stack([emg[m]['data'][:] for m in muscles], 1).astype(np.float64)
            times = emg[muscles[0]]['timestamps'][:]
            for m in muscles:
                assert np.array_equal(emg[m]['timestamps'][:], times)
            day = re.search(r'ses-(\d{8})', path.name).group(1)
        else:
            raise ValueError(dataset)
        mask = f['acquisition/eval_mask/data'][:].astype(bool)
    assert len(mask) == len(target) == len(times)
    return Block(dataset, split, day, path.stem, _bin(trains, times), target, mask, times)


def blocks(dataset, splits):
    """All files for the requested splits, sorted by (day, name). Verifies each file against the manifest digest size."""
    manifest = json.loads((ROOT / f'trust/manifest_{dataset}.json').read_text())
    out = []
    for a in manifest['assets']:
        p = ROOT / 'data/falcon' / dataset / a['path']
        if not any(f'-{s}/' in a['path'] for s in splits):
            continue
        assert p.stat().st_size == a['size'], p
        out.append(load(p, dataset))
    return sorted(out, key=lambda b: (b.day, b.name))
