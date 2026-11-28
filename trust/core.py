"""Decoder, label-free trust scores and channel triage shared by develop.py and evaluate.py.

Decoder: a Wiener-style ridge filter on causal spike-count history (6 blocks x 5 bins = 600 ms, the
FALCON H1 Wiener-filter history length). Features are z-scored with training statistics unless a
label-free re-normalisation uses the new block's own unlabeled neural data.

Every score in SCORES is computed from neural data only (training neural data + new-block neural
data). None reads behavior from the block being scored.
"""
import numpy as np
from sklearn.metrics import r2_score

NB, W = 6, 5            # history blocks x bins per block (600 ms)
SEG = 3000              # 60 s segments for within-training variability (bins)
SD_FLOOR = 0.5          # counts per 100 ms block; stops near-silent training channels from exploding on a new day


def history(spikes):
    """(T, C) counts -> (T, C*NB) causal block sums, channel-major. Bins before t=0 are zero-padded."""
    T, C = spikes.shape
    cs = np.vstack([np.zeros((1, C)), np.cumsum(spikes, 0, dtype=np.float64)])
    out = np.empty((T, C, NB))
    t = np.arange(T)
    for k in range(NB):
        hi = np.clip(t + 1 - k * W, 0, T)
        lo = np.clip(t + 1 - (k + 1) * W, 0, T)
        out[:, :, k] = cs[hi] - cs[lo]
    return out.reshape(T, C * NB)


def r2(y, p):
    return float(r2_score(y, p, multioutput='variance_weighted'))


class Decoder:
    """Ridge on standardized history features. Supports refitting on any channel subset from one Gram matrix."""

    def __init__(self, train_blocks, alpha):
        X = np.vstack([history(b.spikes)[b.mask] for b in train_blocks])
        Y = np.vstack([b.target[b.mask] for b in train_blocks])
        self.C = train_blocks[0].spikes.shape[1]
        self.mu, self.sd = X.mean(0), X.std(0) + SD_FLOOR
        Z = (X - self.mu) / self.sd
        self.ymu = Y.mean(0)
        self.G = Z.T @ Z
        self.b = Z.T @ (Y - self.ymu)
        self.n = len(Z)
        self.alpha = alpha
        self.Ztrain = Z
        self.W = self.solve(np.arange(self.C))

    def cols(self, channels):
        return (np.asarray(channels)[:, None] * NB + np.arange(NB)).ravel()

    def solve(self, channels):
        idx = self.cols(channels)
        A = self.G[np.ix_(idx, idx)] + self.alpha * self.n * np.eye(len(idx))
        w = np.zeros((self.C * NB, self.b.shape[1]))
        w[idx] = np.linalg.solve(A, self.b[idx])
        return w

    def z(self, block, renorm=False):
        X = history(block.spikes)
        if renorm:   # label-free: this block's own neural mean/sd
            return (X - X.mean(0)) / (X.std(0) + SD_FLOOR)
        return (X - self.mu) / self.sd

    def predict(self, block, w=None, renorm=False):
        return self.z(block, renorm) @ (self.W if w is None else w) + self.ymu


# ---------------------------------------------------------------- label-free trust scores

def _rates(spikes):
    """Mean rate per channel in 60 s segments, (segments, C)."""
    n = max(1, len(spikes) // SEG)
    return np.stack([s.mean(0) for s in np.array_split(spikes, n)])


def channel_z(train_blocks, block):
    """Per-channel log-rate shift of the new block, in units of within-training segment-to-segment SD."""
    seg = np.vstack([_rates(b.spikes) for b in train_blocks])
    lr = np.log(seg + 1e-3)
    new = np.log(block.spikes.mean(0) + 1e-3)
    sd = lr.std(0) + 0.05
    return (new - lr.mean(0)) / sd


def _pca(Z, k=10):
    _, _, vt = np.linalg.svd(Z[:: max(1, len(Z) // 20000)], full_matrices=False)
    return vt[:k]


def _gauss_kl(a, b):
    """KL(N_a || N_b) between Gaussian fits of rows of a and b."""
    ma, mb = a.mean(0), b.mean(0)
    Sa, Sb = np.cov(a.T) + 1e-6 * np.eye(a.shape[1]), np.cov(b.T) + 1e-6 * np.eye(a.shape[1])
    Sbi = np.linalg.inv(Sb)
    k = a.shape[1]
    return 0.5 * (np.trace(Sbi @ Sa) + (mb - ma) @ Sbi @ (mb - ma) - k + np.linalg.slogdet(Sb)[1] - np.linalg.slogdet(Sa)[1])


class Scorer:
    def __init__(self, dec, train_blocks):
        self.dec, self.train = dec, train_blocks
        Z = dec.Ztrain
        self.V = _pca(Z)
        self.Ptrain = Z @ self.V.T
        self.resid_train = 1 - (self.Ptrain ** 2).sum() / (Z ** 2).sum()
        self.pow_train = np.mean((Z @ dec.W) ** 2)
        # ensemble of decoders, each fit on one chronological third of the training data
        n = dec.n
        self.members = []
        Y = np.vstack([b.target[b.mask] for b in train_blocks]) - dec.ymu
        for part in np.array_split(np.arange(n), 3):
            Zp = Z[part]
            self.members.append(np.linalg.solve(Zp.T @ Zp + dec.alpha * len(part) * np.eye(Z.shape[1]), Zp.T @ Y[part]))
        self.last_day = max(int(b.day) for b in train_blocks)

    def scores(self, block):
        dec = self.dec
        Z = dec.z(block)[block.mask]
        P = Z @ self.V.T
        out = {}
        from datetime import date
        d = lambda s: date(int(s[:4]), int(s[4:6]), int(s[6:]))
        out['days_elapsed'] = (d(block.day) - d(str(self.last_day))).days
        out['kl'] = _gauss_kl(P, self.Ptrain)
        out['rate_shift'] = float(np.median(np.abs(channel_z(self.train, block))))
        out['manifold_residual'] = float(1 - (P ** 2).sum() / (Z ** 2).sum() - self.resid_train)
        out['output_power'] = float(abs(np.log(np.mean((Z @ dec.W) ** 2) / self.pow_train)))
        preds = np.stack([Z @ w for w in self.members])
        out['ensemble_disagreement'] = float(preds.var(0).mean() / (preds.mean(0).var(0).mean() + 1e-12))
        # self-consistency: how far the frozen-normalised output moves when the block's own neural statistics are used
        a, b = dec.predict(block)[block.mask], dec.predict(block, renorm=True)[block.mask]
        out['renorm_discrepancy'] = float(((a - b) ** 2).mean() / (b.var(0).mean() + 1e-12))
        # same idea inside the re-normalised decoder: ensemble members disagree on re-normalised input
        Zr = dec.z(block, renorm=True)[block.mask]
        pr = np.stack([Zr @ w for w in self.members])
        out['renorm_ensemble_disagreement'] = float(pr.var(0).mean() / (pr.mean(0).var(0).mean() + 1e-12))
        return out


SCORES = ['kl', 'rate_shift', 'manifold_residual', 'output_power', 'ensemble_disagreement',
          'renorm_discrepancy', 'renorm_ensemble_disagreement']


# ---------------------------------------------------------------- channel triage

def triage(dec, train_blocks, block, tau, renorm):
    """Label-free: drop channels whose rate shift |z| exceeds tau, refit on training data without them."""
    z = channel_z(train_blocks, block)
    keep = np.flatnonzero(np.abs(z) <= tau) if np.isfinite(tau) else np.arange(dec.C)
    w = dec.solve(keep)
    return dec.predict(block, w, renorm), dec.C - len(keep)


def random_drop(dec, block, n_drop, renorm, rng, draws):
    out = []
    for _ in range(draws):
        keep = np.sort(rng.choice(dec.C, dec.C - n_drop, replace=False))
        out.append(r2(block.target[block.mask], dec.predict(block, dec.solve(keep), renorm)[block.mask]))
    return np.array(out)
