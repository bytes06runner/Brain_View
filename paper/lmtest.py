"""Does an earlier-sessions phoneme LM correct a stale decoder? Decode-only test (no adaptation)."""
import sys, time
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'paper'))
import adapt as A, t15, phonelm

def past_seqs(j, exclude):
    out = []
    for s in A.D.S[:j]:
        for sp in ('train', 'val'):
            out += [t['phonemes'] for t in t15.load(s, sp) if 'phonemes' in t and str(t['sentence']).strip().lower() not in exclude]
    return out

if __name__ == '__main__':
    for j in map(int, sys.argv[1:]):
        s = A.D.S[j]
        val = [t for t in t15.load(s, 'val') if 'phonemes' in t]
        lm = phonelm.NGram(past_seqs(j, {str(t['sentence']).strip().lower() for t in val}), order=4)
        xv = [A.smooth(t['x']) for t in val]; refs = [t['phonemes'] for t in val]
        for name, (W, b) in {'stale': (A.D.W[j - 1], A.D.B[j - 1]), 'own': (A.D.W[j], A.D.B[j])}.items():
            with torch.no_grad():
                lps = []
                for i in range(0, len(xv), 16):
                    lp, lens = A.forward(xv[i:i + 16], W.to(A.dev), b.to(A.dev))
                    lp = lp.float().cpu().numpy(); lps += [lp[k, :L] for k, L in enumerate(lens.tolist())]
            g = A.per([t15.greedy(l) for l in lps], refs)
            t0 = time.time()
            res = {f'a{a}_b{bb}': A.per([phonelm.beam(l, lm, alpha=a, beta=bb) for l in lps], refs) for a, bb in [(0.3, 0.5), (0.6, 1.0), (1.0, 1.5)]}
            print(j, s, name, f'greedy={g:.3f}', ' '.join(f'{k}={v:.3f}' for k, v in res.items()), f'({time.time()-t0:.0f}s)', flush=True)
