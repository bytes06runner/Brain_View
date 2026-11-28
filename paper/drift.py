"""What does 20 months of drift look like in human speech motor cortex? (T15, released decoder + raw features)

Part A ('layers'): the released GRU learned one affine input map (W_d, b_d; 512x512) per session, supervised by labels.
Their differences are a label-derived record of how the input mapping drifted. We measure: distance from identity,
how fast maps change with days elapsed, and how many dimensions the across-day variation occupies (SVD).
Part B ('features'): raw per-session feature statistics (mean, per-feature scale, covariance subspace) on the
labelled train+val trials, to see which drift components (offset, gain, mixing) dominate.
Writes paper/drift_layers.json, paper/drift_features.json.
"""
import json, sys
from datetime import date
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'paper'))


def day_of(s):  # 't15.2023.08.11' -> date
    y, m, d = map(int, s.split('.')[1:])
    return date(y, m, d)


def load_layers():
    import torch, yaml
    mdir = ROOT / 'data/t15/t15_pretrained_rnn_baseline/checkpoint'
    safe = [(np._core.multiarray.scalar, 'numpy.core.multiarray.scalar'), np.dtype, type(np.dtype('float64'))]
    with torch.serialization.safe_globals(safe):
        ck = torch.load(mdir / 'best_checkpoint', map_location='cpu', weights_only=True)
    sd = {k.replace('module.', '').replace('_orig_mod.', ''): v for k, v in ck['model_state_dict'].items()}
    S = yaml.safe_load((mdir / 'args.yaml').read_text())['dataset']['sessions']
    W = np.stack([sd[f'day_weights.{i}'].float().numpy() for i in range(len(S))])
    b = np.stack([sd[f'day_biases.{i}'].float().numpy().ravel() for i in range(len(S))])
    return S, W, b


def layers():
    S, W, b = load_layers()
    t = np.array([(day_of(s) - day_of(S[0])).days for s in S])
    I = np.eye(W.shape[1])
    fro = lambda A: float(np.linalg.norm(A))
    out = dict(sessions=S, day=t.tolist(), n=len(S), dim=W.shape[1])
    out['dist_from_identity'] = [fro(w - I) / fro(I) for w in W]
    out['consecutive_change'] = [fro(W[i + 1] - W[i]) / fro(W[i]) for i in range(len(S) - 1)]
    # change vs days apart, all pairs
    pairs = [(abs(t[i] - t[j]), fro(W[i] - W[j]) / fro(I)) for i in range(len(S)) for j in range(i + 1, len(S))]
    gap, d = map(np.array, zip(*pairs))
    out['pair_gap_days'] = gap.tolist(); out['pair_dist'] = d.tolist()
    from scipy.stats import spearmanr
    out['spearman_dist_vs_gap'] = float(spearmanr(gap, d)[0])
    # dimensionality of across-day variation: stack (W_d - mean W) and SVD
    D = (W - W.mean(0)).reshape(len(S), -1)
    sv = np.linalg.svd(D, compute_uv=False)
    ev = sv ** 2 / (sv ** 2).sum()
    out['across_day_variance_explained'] = np.cumsum(ev).tolist()
    out['k_for_90pct'] = int(np.searchsorted(np.cumsum(ev), 0.90) + 1)
    # within each map: is (W_d - I) low-rank? effective rank via singular-value entropy
    def erank(A):
        s = np.linalg.svd(A, compute_uv=False); p = s / s.sum()
        return float(np.exp(-(p * np.log(p + 1e-12)).sum()))
    out['effective_rank_W_minus_I'] = [erank(w - I) for w in W]
    out['effective_rank_consecutive_diff'] = [erank(W[i + 1] - W[i]) for i in range(len(S) - 1)]
    # how much of each map is diagonal (per-feature gain) vs off-diagonal (mixing)?
    out['diag_fraction_of_W_minus_I'] = [float(np.linalg.norm(np.diag(np.diag(w - I))) ** 2 / np.linalg.norm(w - I) ** 2) for w in W]
    (ROOT / 'paper/drift_layers.json').write_text(json.dumps(out))
    print('sessions', len(S), 'span days', int(t[-1]))
    print('dist from identity  median %.3f  range %.3f-%.3f' % (np.median(out['dist_from_identity']), min(out['dist_from_identity']), max(out['dist_from_identity'])))
    print('consecutive change  median %.3f' % np.median(out['consecutive_change']))
    print('spearman(map distance, days apart) %.3f' % out['spearman_dist_vs_gap'])
    print('across-day variance explained by top 1,3,5,10 dims:', [round(out['across_day_variance_explained'][k - 1], 3) for k in (1, 3, 5, 10)], 'k90', out['k_for_90pct'])
    print('effective rank of W-I  median %.1f of %d' % (np.median(out['effective_rank_W_minus_I']), W.shape[1]))
    print('diagonal (gain) share of W-I  median %.3f' % np.median(out['diag_fraction_of_W_minus_I']))


def features():
    import t15
    S = t15.sessions()
    rows = []
    for s in S:
        X = np.concatenate([t['x'] for sp in ('train', 'val') for t in t15.load(s, sp)])
        rows.append(dict(session=s, mean=X.mean(0), sd=X.std(0), C=np.cov(X[::4].T), n=len(X)))
        print(s, len(X), flush=True)
    ref = rows[0]
    t = [(day_of(r['session']) - day_of(S[0])).days for r in rows]
    def top_pcs(C, k=20):
        w, v = np.linalg.eigh(C); return v[:, ::-1][:, :k]
    def angle(A, B):  # mean cos^2 of principal angles between subspaces
        return float((np.linalg.svd(A.T @ B, compute_uv=False) ** 2).mean())
    out = dict(sessions=S, day=t,
               mean_abs=[float(np.abs(r['mean']).mean()) for r in rows],
               sd_mean=[float(r['sd'].mean()) for r in rows],
               mean_shift_vs_first=[float(np.linalg.norm(r['mean'] - ref['mean']) / np.sqrt(len(ref['mean']))) for r in rows],
               log_gain_shift_vs_first=[float(np.abs(np.log(r['sd'] + 1e-6) - np.log(ref['sd'] + 1e-6)).mean()) for r in rows],
               subspace_overlap_vs_first=[angle(top_pcs(ref['C']), top_pcs(r['C'])) for r in rows],
               subspace_overlap_consecutive=[angle(top_pcs(rows[i]['C']), top_pcs(rows[i + 1]['C'])) for i in range(len(rows) - 1)])
    (ROOT / 'paper/drift_features.json').write_text(json.dumps(out))
    print('feature mean |x| per session (already normalised?):', np.round(out['mean_abs'][:5], 3), '... sd', np.round(out['sd_mean'][:5], 3))
    print('top-20 PC subspace overlap with first session: first 5', np.round(out['subspace_overlap_vs_first'][:5], 3), 'last 5', np.round(out['subspace_overlap_vs_first'][-5:], 3))
    print('consecutive overlap median', round(float(np.median(out['subspace_overlap_consecutive'])), 3))


if __name__ == '__main__':
    {'layers': layers, 'features': features}[sys.argv[1]]()
