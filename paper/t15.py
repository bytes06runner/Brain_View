"""T15 speech BCI (Card et al. 2024, Dryad dncjsxm85, CC0): verify, load, run the released GRU, score signals.

Usage:
  .venv/bin/python paper/t15.py verify      # SHA-256 of local files vs Dryad's published digests, then unzip
  .venv/bin/python paper/t15.py infer       # released pretrained RNN on every labelled val trial -> logits + signals

Writes data/t15_logits/<session>_<split>.npz (git-ignored) and paper/t15_released_val.csv (one row per sentence).
The released model was trained on every session's train split, so this is the *in-distribution* reference arm.
"""
import csv, hashlib, json, sys, zipfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import os
DATA = Path(os.environ.get('T15_DATA', ROOT / 'data/t15'))            # contains hdf5_data_final/
REPO = Path(os.environ.get('NEJM_REPO', ROOT / 'data/nejm-brain-to-text'))
OUT = ROOT / 'data/t15_logits'
# Published by Dryad for doi:10.5061/dryad.dncjsxm85, version 374060 (api/v2/versions/374060/files)
DRYAD_SHA256 = {
    'README.md': '3516e6c4c20cfc8c66e5b73fe70474208093ce807034f32f1500087622908e70',
    't15_copyTask_neuralData.zip': 'fb828fa7ef937aca405d6912addc876f6747f75a8a1711f6d2052aacf34ec5b5',
    't15_copyTask.pkl': '7313b9a1102794cfd31455a85d3d16a1aca962aa730a7134d9346fb8f5e165e3',
    't15_pretrained_rnn_baseline.zip': '04ab2275eeb48abad9b4011dde6f7c9e5dd9f643b8a677c1ba5e06dc53bb4111',
}
PHONEMES = ['BLANK', 'AA', 'AE', 'AH', 'AO', 'AW', 'AY', 'B', 'CH', 'D', 'DH', 'EH', 'ER', 'EY', 'F', 'G', 'HH', 'IH',
            'IY', 'JH', 'K', 'L', 'M', 'N', 'NG', 'OW', 'OY', 'P', 'R', 'S', 'SH', 'T', 'TH', 'UH', 'UW', 'V', 'W', 'Y',
            'Z', 'ZH', '|']


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def verify():
    rec = {}
    for name, want in DRYAD_SHA256.items():
        got = sha256(DATA / name)
        assert got == want, f'{name}: {got} != Dryad {want}'
        rec[name] = got
        print('ok', name, flush=True)
    for z in ('t15_copyTask_neuralData.zip', 't15_pretrained_rnn_baseline.zip'):
        with zipfile.ZipFile(DATA / z) as f:
            f.extractall(DATA)
    (ROOT / 'paper/manifest_t15.json').write_text(json.dumps(dict(
        source='Dryad doi:10.5061/dryad.dncjsxm85 version 374060 (CC0-1.0)',
        fetched_via='https://huggingface.co/datasets/yw784/brain-to-text-25-competition (byte-identical mirror)',
        sha256=rec), indent=1))


def sessions():
    return sorted(p.name for p in (DATA / 'hdf5_data_final').iterdir() if p.is_dir())


def load(session, split):
    import h5py
    path = DATA / 'hdf5_data_final' / session / f'data_{split}.hdf5'
    if not path.exists():
        return []
    out = []
    with h5py.File(path, 'r') as f:
        for key in f:
            g = f[key]
            tr = dict(session=session, split=split, block=int(g.attrs['block_num']), trial=int(g.attrs['trial_num']),
                      x=g['input_features'][:].astype(np.float32))
            if 'seq_class_ids' in g:
                n = int(g.attrs['seq_len'])
                tr['phonemes'] = g['seq_class_ids'][:n].astype(int)
                tr['sentence'] = g.attrs['sentence_label']
            out.append(tr)
    return out


def edit_distance(a, b):
    d = np.arange(len(b) + 1)
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return int(d[-1])


def greedy(logits):
    k = logits.argmax(-1)
    keep = np.r_[True, k[1:] != k[:-1]] & (k != 0)
    return k[keep]


def signals(logits):
    """Label-free, output-side confidence signals for one sentence (T x 41 logits)."""
    z = logits - logits.max(-1, keepdims=True)
    p = np.exp(z); p /= p.sum(-1, keepdims=True)
    k = p.argmax(-1)
    emit = k != 0                                   # frames whose argmax is a phoneme, not blank
    top = np.sort(p, -1)
    ent = -(p * np.log(p + 1e-12)).sum(-1)
    s = dict(frames=len(p), emitted=int(emit.sum()))
    s['mean_maxprob_emit'] = float(p.max(-1)[emit].mean()) if emit.any() else 1.0
    s['min_maxprob_emit'] = float(p.max(-1)[emit].min()) if emit.any() else 1.0
    s['mean_margin_emit'] = float((top[:, -1] - top[:, -2])[emit].mean()) if emit.any() else 1.0
    s['mean_entropy'] = float(ent.mean())
    s['mean_entropy_emit'] = float(ent[emit].mean()) if emit.any() else 0.0
    s['greedy_logprob_per_frame'] = float(np.log(p.max(-1) + 1e-12).mean())
    return s


def infer(splits=('val',)):
    import torch, yaml
    sys.path.insert(0, str(REPO / 'model_training'))
    from rnn_model import GRUDecoder
    from data_augmentations import gauss_smooth
    mdir = DATA / 't15_pretrained_rnn_baseline'
    args = yaml.safe_load((mdir / 'checkpoint/args.yaml').read_text())
    m = args['model']
    model = GRUDecoder(neural_dim=m['n_input_features'], n_units=m['n_units'], n_days=len(args['dataset']['sessions']),
                       n_classes=args['dataset']['n_classes'], rnn_dropout=m['rnn_dropout'],
                       input_dropout=m['input_network']['input_layer_dropout'], n_layers=m['n_layers'],
                       patch_size=m['patch_size'], patch_stride=m['patch_stride'])
    # Tensors-only loading (no arbitrary pickle execution). The checkpoint stores val metrics as NumPy scalars,
    # which are allowlisted under their NumPy-1 pickled name.
    safe = [(np._core.multiarray.scalar, 'numpy.core.multiarray.scalar'), np.dtype, type(np.dtype('float64'))]
    with torch.serialization.safe_globals(safe):
        ck = torch.load(mdir / 'checkpoint/best_checkpoint', map_location='cpu', weights_only=True)
    sd = {k.replace('module.', '').replace('_orig_mod.', ''): v for k, v in ck['model_state_dict'].items()}
    model.load_state_dict(sd); model.eval()
    tf = args['dataset']['data_transforms']
    OUT.mkdir(exist_ok=True)
    rows = []
    days = args['dataset']['sessions']
    for s in sessions():
        for split in splits:
            trials = [t for t in load(s, split) if 'phonemes' in t]
            if not trials:
                continue
            saved = {}
            for t in trials:
                x = torch.from_numpy(t['x'])[None]
                with torch.no_grad():
                    x = gauss_smooth(inputs=x, device='cpu', smooth_kernel_std=tf['smooth_kernel_std'],
                                     smooth_kernel_size=tf['smooth_kernel_size'], padding='valid')
                    logits = model(x=x, day_idx=torch.tensor([days.index(s)]))[0].float().numpy()
                hyp = greedy(logits); ref = t['phonemes']
                ed = edit_distance(hyp, ref)
                rows.append(dict(session=s, split=split, block=t['block'], trial=t['trial'], sentence=t['sentence'],
                                 n_ref=len(ref), edits=ed, per=ed / len(ref), exact=int(ed == 0), **signals(logits)))
                saved[f"{t['block']}_{t['trial']}"] = logits.astype(np.float16)
            np.savez_compressed(OUT / f'{s}_{split}.npz', **saved)
            r = [q for q in rows if q['session'] == s and q['split'] == split]
            print(s, split, len(r), 'PER', round(sum(q['edits'] for q in r) / sum(q['n_ref'] for q in r), 4), flush=True)
    with (ROOT / 'paper/t15_released_val.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    tot = sum(q['edits'] for q in rows) / sum(q['n_ref'] for q in rows)
    print('overall PER', round(tot, 4), 'sentences', len(rows))


if __name__ == '__main__':
    {'verify': verify, 'infer': infer}[sys.argv[1]]()
