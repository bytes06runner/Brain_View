"""Independent re-implementation of the headline numbers in trust/results.json.

Shares no code with data.py/core.py: reads NWB with h5py directly, bins with np.histogram per bin edge pair,
builds history features with np.convolve, fits sklearn Ridge, and recomputes rate_shift, frozen and
re-normalised R2 per held-out block, E1 Spearman and E3 sign counts. Writes trust/verification.json.
"""
import csv, glob, json, re
from pathlib import Path
import h5py
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parents[1]
F = json.loads((ROOT / 'trust/frozen.json').read_text())


def read(path, ds):
    with h5py.File(path, 'r') as f:
        st, ix = f['units/spike_times'][:], f['units/spike_times_index'][:]
        trains = np.split(st, ix[:-1])
        if ds == 'h1':
            y = f['acquisition/OpenLoopKinematicsVelocity/data'][:].astype(float)
            g = f['acquisition/OpenLoopKinematics/starting_time']
            t = g[()] + np.arange(len(y)) * g.attrs['rate']
        else:
            names = sorted(f['acquisition/preprocessed_emg'])
            y = np.column_stack([f[f'acquisition/preprocessed_emg/{m}/data'][:] for m in names])
            t = f[f'acquisition/preprocessed_emg/{names[0]}/timestamps'][:]
        m = f['acquisition/eval_mask/data'][:].astype(bool)
    assert np.allclose(np.diff(t), 0.02), 'verifier assumes contiguous 20 ms bins'
    edges = np.r_[t[0] - 0.02, t]
    X = np.column_stack([np.histogram(s, bins=edges)[0] for s in trains])
    return X.astype(float), y, m, re.search(r'ses-(\d{8})', str(path)).group(1)


def hist(X):
    k = np.ones(5)
    sm = np.column_stack([np.convolve(X[:, c], k)[:len(X)] for c in range(X.shape[1])])   # causal 5-bin sums
    lag = lambda a, d: np.vstack([np.zeros((d, a.shape[1])), a[:len(a) - d]])
    return np.stack([lag(sm, 5 * j) for j in range(6)], 2).reshape(len(X), -1)


def files(ds, split):
    return sorted(glob.glob(str(ROOT / f'data/falcon/{ds}/*-{split}/*.nwb')))


out = {}
for ds in ('h1', 'm1'):
    tr = [read(p, ds) for p in files(ds, 'held-in-calib')]
    H = np.vstack([hist(x)[m] for x, y, m, _ in tr]); Y = np.vstack([y[m] for x, y, m, _ in tr])
    mu, sd = H.mean(0), H.std(0) + 0.5
    model = Ridge(alpha=F['alpha'][ds] * len(H)).fit((H - mu) / sd, Y)
    # rate_shift: 60 s segments of each training file
    seg = np.vstack([np.stack([s.mean(0) for s in np.array_split(x, max(1, len(x) // 3000))]) for x, *_ in tr])
    L = np.log(seg + 1e-3)
    rows = []
    for p in files(ds, 'held-out-calib'):
        x, y, m, day = read(p, ds)
        Hn = hist(x)
        z = (np.log(x.mean(0) + 1e-3) - L.mean(0)) / (L.std(0) + 0.05)
        rows.append(dict(block=Path(p).stem, day=day, rate_shift=float(np.median(np.abs(z))),
                         r2_frozen=r2_score(y[m], model.predict((Hn - mu) / sd)[m], multioutput='variance_weighted'),
                         r2_renorm_only=r2_score(y[m], model.predict((Hn - Hn.mean(0)) / (Hn.std(0) + 0.5))[m], multioutput='variance_weighted')))
    ref = {r['block']: r for r in csv.DictReader((ROOT / 'trust/blocks.csv').open()) if r['dataset'] == ds}
    diffs = {k: max(abs(r[k] - float(ref[r['block']][k])) for r in rows) for k in ('rate_shift', 'r2_frozen', 'r2_renorm_only')}
    gain = [r['r2_renorm_only'] - r['r2_frozen'] for r in rows]
    out[ds] = dict(blocks=len(rows), max_abs_diff_vs_main=diffs,
                   mean_r2_frozen=float(np.mean([r['r2_frozen'] for r in rows])),
                   mean_r2_renorm_only=float(np.mean([r['r2_renorm_only'] for r in rows])),
                   renorm_wins=int(sum(g > 0 for g in gain)),
                   spearman_rate_shift_vs_renorm_only=float(spearmanr([r['rate_shift'] for r in rows], [r['r2_renorm_only'] for r in rows])[0]))
    print(ds, json.dumps(out[ds], indent=1), flush=True)
(ROOT / 'trust/verification.json').write_text(json.dumps(out, indent=1))
