"""Is a decoded sentence made of real English words? A decoder-independent, drift-free error signal.

Under neural drift the decoder's own confidence (entropy) stays low while its error rises (frozen chronological
model: calibration-tuned entropy threshold admits 41% PER in deployment against a 10% target). Lexical validity is
judged against the CMU Pronouncing Dictionary, which knows nothing about the neural signal, so it cannot be fooled by
an overconfident decoder in the same way.

Usage: .venv/bin/python -I paper/lexcheck.py <chronological_checkpoint_dir>
Caches logits in data/t15_chrono/logits/ (git-ignored); writes paper/lexcheck.csv (one row per val sentence).
"""
import csv, sys
from pathlib import Path
import os
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'paper'))
import t15

TASK = os.environ.get('TASK', 't15')       # 't15': phoneme ids, words are pronunciations; 'h2': character ids
N_CAL = 15
SEP = 40                                    # T15 word-boundary class '|'
H2_CHARS = ['BLANK'] + list("abcdefghijklmnopqrstuvwxyz") + ['>', '~', ',', '?', "'"]   # as in h2_convert.py
H2_SEP = {27, 28}                           # '>' space and '~' period end a word; ',' and '?' are stripped
CMU = Path(os.environ.get('CMUDICT', ROOT / 'data/cmudict/cmudict.dict'))    # cmusphinx/cmudict @0f8072f8, BSD-2; sha256 81917843...3d22
CACHE = ROOT / 'data/t15_chrono/logits'


def lexicon():
    if TASK == 'h2':                         # handwriting: the set of spelled CMU words
        return {line.split()[0].split('(')[0].lower(): 1 for line in CMU.read_text(encoding='latin-1').splitlines()
                if line and not line.startswith(';;;')}
    return _prons()


def _prons():
    """Set of pronunciations (tuples of T15 phoneme ids, stress removed) and the word for each."""
    idx = {p: i for i, p in enumerate(t15.PHONEMES)}
    prons = {}
    for line in CMU.read_text(encoding='latin-1').splitlines():
        if not line or line.startswith(';;;'):
            continue
        word, *ph = line.split('#')[0].split()
        try:
            key = tuple(idx[''.join(c for c in p if not c.isdigit())] for p in ph)
        except KeyError:
            continue
        prons.setdefault(key, word.split('(')[0])
    return prons


def words(seq):
    if TASK == 'h2':
        out, cur = [], ''
        for k in list(seq) + [27]:
            k = int(k)
            if k in H2_SEP:
                if cur:
                    out.append(cur)
                cur = ''
            elif H2_CHARS[k] not in (',', '?'):
                cur += H2_CHARS[k]
        return out
    out, cur = [], []
    for k in list(seq) + [SEP]:
        if k == SEP:
            if cur:
                out.append(tuple(cur))
            cur = []
        else:
            cur.append(int(k))
    return out


def lex_rate(seq, prons):
    w = words(seq)
    return (sum(x in prons for x in w) / len(w)) if w else 0.0, len(w)


def val_logits(ck):
    """Logits for every labelled val sentence: own day map in calibration, the last calibration map afterwards."""
    import torch, model_io
    torch.set_num_threads(4)
    CACHE.mkdir(parents=True, exist_ok=True)
    dec = None
    out = []
    for j, s in enumerate(t15.sessions()):
        val = [t for t in t15.load(s, 'val') if 'phonemes' in t]
        if not val:
            continue
        f = CACHE / f'{s}_val.npz'
        if f.exists():
            z = np.load(f); L = [z[str(k)].astype(np.float32) for k in range(len(val))]
        else:
            dec = dec or model_io.Decoder(ck, 'cpu')
            assert dec.sessions == t15.sessions()[:N_CAL]
            m = j if j < N_CAL else N_CAL - 1
            L = dec.logits([dec.smooth(t['x']) for t in val], dec.W[m], dec.B[m])
            np.savez_compressed(f, **{str(k): l.astype(np.float16) for k, l in enumerate(L)})
            print(s, len(val), flush=True)
        out += [(j, s, t, l) for t, l in zip(val, L)]
    return out


if __name__ == '__main__':
    prons = lexicon()
    print('CMU pronunciations', len(prons))
    rows = []
    for j, s, t, l in val_logits(sys.argv[1]):
        hyp, ref = t15.greedy(l), t['phonemes']
        lr, nw = lex_rate(hyp, prons)
        rr, _ = lex_rate(ref, prons)
        rows.append(dict(session=s, idx=j, period='calibration' if j < N_CAL else 'deployment', block=t['block'],
                         trial=t['trial'], edits=t15.edit_distance(hyp, ref), n_ref=len(ref), hyp_words=nw,
                         lex_rate=round(lr, 4), ref_lex_rate=round(rr, 4),
                         **{k: v for k, v in t15.signals(l).items() if k in ('mean_entropy_emit', 'mean_maxprob_emit')}))
    with (ROOT / 'paper/lexcheck.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('sentences', len(rows))
