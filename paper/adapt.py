"""Label-free recalibration of a speech BCI's day map from the participant's own unlabeled attempts.

For a new session j we start from the previous session's map and never read a single label from session j's
training split. Methods (only the 512x512 day map + bias are updated; the GRU core stays frozen):
  tent      minimise mean prediction entropy on all unlabeled sentences (test-time entropy minimisation)
  pseudo    self-training: decode unlabeled sentences, admit only the most confident fraction q (by mean
            emitted-frame entropy), fit the day map to its own admitted outputs with CTC, repeat for R rounds
Both are anchored to the starting map by an L2 penalty. Scoring uses session j's val labels only.
Usage: .venv/bin/python -I paper/adapt.py <method> <first_session_index> <last_session_index> [q] [rounds]
"""
import csv, sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'paper'))
import daylayer as D          # loads the released model, maps W/B, smoothing settings
import t15

dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
model = D.model.to(dev)
for p in model.parameters():
    p.requires_grad_(False)
KS, KZ = D.tf['smooth_kernel_std'], D.tf['smooth_kernel_size']


def smooth(x):
    return D.gauss_smooth(inputs=torch.from_numpy(x)[None], device='cpu', smooth_kernel_std=KS,
                          smooth_kernel_size=KZ, padding='valid')[0]


def forward(xs, W, b):
    """xs: list of smoothed (T,512) tensors. Returns padded log-probs (B,L,41) and output lengths."""
    T = max(len(x) for x in xs)
    X = torch.zeros(len(xs), T, 512)
    for i, x in enumerate(xs):
        X[i, :len(x)] = x
    X = X.to(dev)
    h = model.day_layer_activation(X @ W + b)
    h = h.unsqueeze(1).permute(0, 3, 1, 2).unfold(3, model.patch_size, model.patch_stride).squeeze(2).permute(0, 2, 3, 1)
    h = h.reshape(len(xs), h.size(1), -1)
    out, _ = model.gru(h, model.h0.expand(model.n_layers, len(xs), model.n_units).contiguous())
    lens = torch.tensor([(len(x) - model.patch_size) // model.patch_stride + 1 for x in xs])
    return F.log_softmax(model.out(out), -1), lens


def decode(xs, W, b, bs=16):
    hyps, ents = [], []
    with torch.no_grad():
        for i in range(0, len(xs), bs):
            lp, lens = forward(xs[i:i + bs], W, b)
            lp = lp.float().cpu().numpy()
            for k, L in enumerate(lens.tolist()):
                logits = lp[k, :L]
                hyps.append(t15.greedy(logits)); ents.append(t15.signals(logits)['mean_entropy_emit'])
    return hyps, np.array(ents)


def per(hyps, refs):
    return sum(t15.edit_distance(h, r) for h, r in zip(hyps, refs)) / sum(len(r) for r in refs)


def adapt(method, xs, W0, b0, q=0.5, rounds=3, epochs=3, lr=3e-3, anchor=1.0, bs=16, labels=None):
    W = W0.clone().to(dev).requires_grad_(True); b = b0.clone().to(dev).requires_grad_(True)
    opt = torch.optim.Adam([W, b], lr=lr)
    W0d, b0d = W0.to(dev), b0.to(dev)
    for r in range(rounds):
        if method == 'oracle':        # CONTROL ONLY: true labels, to check the optimiser can recover at all
            hyps = labels; keep = list(range(len(xs)))
        elif method == 'pseudo':
            hyps, ents = decode(xs, W.detach(), b.detach())
            keep = [i for i in np.argsort(ents)[:max(1, int(q * len(xs)))] if len(hyps[i]) > 0]
        else:
            keep = list(range(len(xs)))
        for _ in range(epochs):
            order = np.random.default_rng(r).permutation(keep)
            for i in range(0, len(order), bs):
                idx = order[i:i + bs]
                lp, lens = forward([xs[k] for k in idx], W, b)
                if method in ('pseudo', 'oracle'):
                    tg = [torch.as_tensor(hyps[k]) for k in idx]
                    loss = F.ctc_loss(lp.transpose(0, 1).float().cpu(), torch.cat(tg), lens, torch.tensor([len(t) for t in tg]),
                                      blank=0, reduction='mean', zero_infinity=True).to(dev)
                else:
                    mask = (torch.arange(lp.size(1))[None] < lens[:, None]).to(dev)
                    ent = -(lp.exp() * lp).sum(-1)
                    loss = (ent * mask).sum() / mask.sum()
                loss = loss + anchor * (((W - W0d) ** 2).sum() + ((b - b0d) ** 2).sum()) / W0d.numel() * 512
                opt.zero_grad(); loss.backward(); opt.step()
    return W.detach(), b.detach()


if __name__ == '__main__':
    method, j0, j1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    q = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
    rounds = int(sys.argv[5]) if len(sys.argv) > 5 else 3
    lr = float(sys.argv[6]) if len(sys.argv) > 6 else 3e-3
    out = ROOT / f'paper/adapt_{method}_v2.csv'
    new = not out.exists()
    with out.open('a') as f:
        w = csv.writer(f)
        if new:
            w.writerow(['session', 'idx', 'method', 'q', 'rounds', 'lr', 'n_unlabeled', 'n_val', 'per_own', 'per_stale', 'per_adapted', 'seconds'])
        for j in range(j0, j1 + 1):
            s = D.S[j]
            val = [t for t in t15.load(s, 'val') if 'phonemes' in t]
            unl = t15.load(s, 'train')            # neural data only; labels are never read
            if not val or not unl:
                continue
            xu = [smooth(t['x']) for t in unl]; xv = [smooth(t['x']) for t in val]; refs = [t['phonemes'] for t in val]
            t0 = time.time()
            Wa, ba = adapt(method, xu, D.W[j - 1], D.B[j - 1], q=q, rounds=rounds, lr=lr,
                           labels=[t['phonemes'] for t in unl] if method == 'oracle' else None)
            res = [per(decode(xv, M.to(dev), c.to(dev))[0], refs) for M, c in ((D.W[j], D.B[j]), (D.W[j - 1], D.B[j - 1]), (Wa, ba))]
            w.writerow([s, j, method, q, rounds, lr, len(unl), len(val), *[round(x, 4) for x in res], round(time.time() - t0)]); f.flush()
            print(j, s, f'own={res[0]:.3f} stale={res[1]:.3f} {method}={res[2]:.3f}', f'({time.time() - t0:.0f}s)', flush=True)
