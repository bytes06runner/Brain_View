"""How much does a speech decoder lose without today's recalibration, and how much can unlabeled data win back?

Released T15 GRU, every session's labelled *val* sentences. The GRU core saw all sessions in training, so this
isolates the value of the day-specific input map (the part that is re-fit with labels each session).
Conditions per session j (j >= 1):
  own          day j's own supervised map (recalibrated upper bound)
  stale_prev   map of the previous session (no recalibration since last session)
  stale_first  map of the first session (months stale)
  mean_other   average of all maps except j
  renorm_prev  previous map after matching today's per-feature mean/SD to the previous session (unlabeled)
  coral_prev   previous map after matching today's full feature covariance to the previous session (unlabeled)
Unlabeled statistics come from day j's *train* split neural data only (no labels); scoring uses val labels.
Writes paper/daylayer.csv (one row per sentence x condition) and prints PER per condition.
"""
import csv, sys
from pathlib import Path
import numpy as np
import torch, yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'paper'))
sys.path.insert(0, str(ROOT / 'data/nejm-brain-to-text/model_training'))
import t15
from rnn_model import GRUDecoder
from data_augmentations import gauss_smooth

torch.set_num_threads(8)
MDIR = ROOT / 'data/t15/t15_pretrained_rnn_baseline/checkpoint'
args = yaml.safe_load((MDIR / 'args.yaml').read_text()); m = args['model']; S = args['dataset']['sessions']
tf = args['dataset']['data_transforms']
model = GRUDecoder(neural_dim=m['n_input_features'], n_units=m['n_units'], n_days=len(S), n_classes=args['dataset']['n_classes'],
                   rnn_dropout=m['rnn_dropout'], input_dropout=m['input_network']['input_layer_dropout'],
                   n_layers=m['n_layers'], patch_size=m['patch_size'], patch_stride=m['patch_stride'])
safe = [(np._core.multiarray.scalar, 'numpy.core.multiarray.scalar'), np.dtype, type(np.dtype('float64'))]
with torch.serialization.safe_globals(safe):
    ck = torch.load(MDIR / 'best_checkpoint', map_location='cpu', weights_only=True)
model.load_state_dict({k.replace('module.', '').replace('_orig_mod.', ''): v for k, v in ck['model_state_dict'].items()})
model.eval()
W = torch.stack([p.detach() for p in model.day_weights]); B = torch.stack([p.detach() for p in model.day_biases])


def run(x, Wd, bd):
    """x: (T,512) raw features. Applies the official smoothing, a given day map, then the shared GRU."""
    with torch.no_grad():
        x = gauss_smooth(inputs=torch.from_numpy(x)[None], device='cpu', smooth_kernel_std=tf['smooth_kernel_std'],
                         smooth_kernel_size=tf['smooth_kernel_size'], padding='valid')
        h = model.day_layer_activation(x @ Wd + bd)
        h = h.unsqueeze(1).permute(0, 3, 1, 2).unfold(3, model.patch_size, model.patch_stride).squeeze(2).permute(0, 2, 3, 1)
        h = h.reshape(1, h.size(1), -1)
        out, _ = model.gru(h, model.h0.expand(model.n_layers, 1, model.n_units).contiguous())
        return model.out(out)[0].numpy()


def stats(session):
    X = np.concatenate([t['x'] for t in t15.load(session, 'train')])
    return X.mean(0), X.std(0) + 1e-3, np.cov(X[::2].T)


def sqrtm(C, inv=False):
    w, v = np.linalg.eigh(C); w = np.clip(w, 1e-6, None)
    return (v * (w ** (-0.5 if inv else 0.5))) @ v.T


if __name__ == '__main__':
    rows = []
    prev = None
    for j, s in enumerate(S):
        val = [t for t in t15.load(s, 'val') if 'phonemes' in t]
        cur = stats(s)
        if j == 0 or not val:
            prev = (s, cur); continue
        mu_p, sd_p, C_p = prev[1]; mu, sd, C = cur
        lam = 0.1 * np.trace(C) / len(C)
        A = sqrtm(C + lam * np.eye(len(C)), inv=True) @ sqrtm(C_p + lam * np.eye(len(C)))
        conds = {
            'own': (lambda x: x, j), 'stale_prev': (lambda x: x, j - 1), 'stale_first': (lambda x: x, 0),
            'mean_other': (lambda x: x, None),
            'renorm_prev': (lambda x: ((x - mu) / sd * sd_p + mu_p).astype(np.float32), j - 1),
            'coral_prev': (lambda x: ((x - mu) @ A + mu_p).astype(np.float32), j - 1),
        }
        Wm = (W.sum(0) - W[j]) / (len(S) - 1); Bm = (B.sum(0) - B[j]) / (len(S) - 1)
        tot = {}
        for name, (f, k) in conds.items():
            Wd, bd = (Wm, Bm) if k is None else (W[k], B[k])
            ed = n = 0
            for t in val:
                logits = run(f(t['x']), Wd, bd)
                e = t15.edit_distance(t15.greedy(logits), t['phonemes'])
                rows.append(dict(session=s, idx=j, cond=name, block=t['block'], trial=t['trial'], edits=e, n_ref=len(t['phonemes']), **t15.signals(logits)))
                ed += e; n += len(t['phonemes'])
            tot[name] = ed / n
        print(j, s, len(val), ' '.join(f'{k}={v:.3f}' for k, v in tot.items()), flush=True)
        prev = (s, cur)
    with (ROOT / 'paper/daylayer.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    import collections
    agg = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        agg[r['cond']][0] += r['edits']; agg[r['cond']][1] += r['n_ref']
    print('OVERALL PER', {k: round(a / b, 4) for k, (a, b) in agg.items()})
