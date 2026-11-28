"""Phoneme n-gram language model + CTC prefix beam search.

The neural signal drifts across days; the phonotactics of English do not. A phoneme LM built only from *earlier*
sessions' labelled sentences (with every sentence of the evaluated session removed) gives a drift-free prior that
can correct a stale decoder's output, and so supply cleaner pseudo-labels for label-free recalibration.
"""
import collections
import numpy as np

V = 41          # 0 = CTC blank, 1..39 phonemes, 40 = word boundary
BOS = -1


class NGram:
    """Interpolated absolute-discounting n-gram over phoneme ids (1..40) with sentence start/end."""

    def __init__(self, seqs, order=4, d=0.75):
        self.n, self.d = order, d
        self.c = [collections.defaultdict(collections.Counter) for _ in range(order)]
        for s in seqs:
            s = [BOS] * (order - 1) + list(s) + [V]          # V = end of sentence
            for i in range(order - 1, len(s)):
                for k in range(order):
                    self.c[k][tuple(s[i - k:i])][s[i]] += 1
        self.vocab = V                                        # phonemes 1..40 plus end symbol
        self.cache = {}

    def logp(self, hist, w):
        key = (hist[-(self.n - 1):], w)
        if key in self.cache:
            return self.cache[key]
        p = 1.0 / self.vocab
        for k in range(0, self.n):
            h = tuple(hist[len(hist) - k:]) if k else ()
            cnt = self.c[k].get(h)
            if not cnt:
                continue
            tot = sum(cnt.values()); types = len(cnt)
            p = max(cnt.get(w, 0) - self.d, 0) / tot + self.d * types / tot * p
        self.cache[key] = r = float(np.log(p))
        return r


def beam(logprobs, lm, alpha=0.5, beta=1.0, width=8, prune=-8.0):
    """CTC prefix beam search with LM shallow fusion. logprobs: (T, 41) log-softmax. Returns best phoneme ids."""
    hist0 = (BOS,) * (lm.n - 1)
    # beams: prefix -> (log p_blank, log p_nonblank)
    beams = {(): (0.0, -np.inf)}
    lse = np.logaddexp
    for t in range(len(logprobs)):
        lp = logprobs[t]
        cand = [c for c in range(1, V) if lp[c] > prune] or [int(lp[1:].argmax()) + 1]
        nxt = collections.defaultdict(lambda: [-np.inf, -np.inf])
        for pre, (pb, pnb) in beams.items():
            tot = lse(pb, pnb)
            e = nxt[pre]; e[0] = lse(e[0], tot + lp[0])                       # blank
            if pre:
                e[1] = lse(e[1], pnb + lp[pre[-1]])                           # repeat collapses
            for c in cand:
                np_ = pre + (c,)
                bonus = alpha * lm.logp(hist0 + pre, c) + beta
                e2 = nxt[np_]
                if pre and c == pre[-1]:
                    e2[1] = lse(e2[1], pb + lp[c] + bonus)                     # needs blank between repeats
                else:
                    e2[1] = lse(e2[1], tot + lp[c] + bonus)
        beams = dict(sorted(nxt.items(), key=lambda kv: -lse(*kv[1]))[:width])
    final = {p: lse(*v) + alpha * lm.logp(hist0 + p, V) for p, v in beams.items()}
    return np.array(max(final, key=final.get), dtype=int)
