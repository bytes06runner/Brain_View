"""Convert FALCON H2 (participant T5, attempted handwriting; DANDI 000950, CC-BY-4.0) into the T15 on-disk format.

After conversion every T15 script (official trainer, chrono_eval.py, selfcal.py) runs on H2 unchanged: set
T15_DATA=<out> and N_CAL to the number of calibration sessions. Classes are characters instead of phonemes.

Layout written: <out>/hdf5_data_final/h2.YYYY.MM.DD/data_{train,val}.hdf5, groups trial_NNNN with
  input_features (T,192) float32  - threshold crossings per 20 ms bin, z-scored per session with that session's
                                    own statistics over all its bins (label-free; available at deployment time)
  seq_class_ids (500,) int32, transcription (500,) int32; attrs n_time_steps, seq_len, block_num, trial_num,
  sentence_label, session.

Split (fixed by the protocol, see h2_protocol.md):
  calibration sessions: train = held-in-calib trials whose index % 5 != 4; val = the rest + held-in-minival
  deployment sessions:  train (unlabeled for self-calibration) = even-index held-in-calib trials;
                        val (scoring only) = odd-index held-in-calib trials + held-in-minival
  held-out-calib sessions (3 trials each; FALCON's sealed test data is not used): val only.

Usage: .venv/bin/python -I paper/h2_convert.py <falcon_h2_dir> <out_dir> <n_calibration_sessions>
"""
import glob, os, sys
from pathlib import Path
import h5py
import numpy as np

CHARS = ['BLANK'] + list("abcdefghijklmnopqrstuvwxyz") + ['>', '~', ',', '?', "'"]      # '>' space, '~' period
IDX = {c: i for i, c in enumerate(CHARS)}
PAD = 500


def read(path):
    h = h5py.File(path, 'r')
    x = h['acquisition/binned_spikes/data'][:].astype(np.float32)
    ts = h['acquisition/binned_spikes/timestamps'][:]
    tr = [(float(a), float(b), c.decode(), int(k), int(bl)) for a, b, c, k, bl in zip(
        h['intervals/trials/start_time'][:], h['intervals/trials/stop_time'][:], h['intervals/trials/cue'][:],
        h['intervals/trials/id'][:], h['intervals/trials/block_num'][:])]
    return x, ts, tr


def write(path, trials, session):
    with h5py.File(path, 'w') as f:
        for n, (x, text, k, bl) in enumerate(trials):
            g = f.create_group(f'trial_{n:04d}')
            ids = np.array([IDX[c] for c in text], np.int32)
            assert 0 < len(ids) <= PAD
            pad = np.zeros(PAD, np.int32); pad[:len(ids)] = ids
            g.create_dataset('input_features', data=x)
            g.create_dataset('seq_class_ids', data=pad)
            g.create_dataset('transcription', data=pad)
            g.attrs.update(n_time_steps=len(x), seq_len=len(ids), block_num=bl, trial_num=k, sentence_label=text,
                           session=session)


def main(src, out, n_cal):
    src, out = Path(src), Path(out) / 'hdf5_data_final'
    dates = sorted({Path(p).name.split('ses-')[1][:8] for p in glob.glob(str(src / '*/*.nwb'))})
    held_in = [d for d in dates if (src / f'sub-T5-held-in-calib/sub-T5-held-in-calib_ses-{d}.nwb').exists()]
    assert len(held_in) > n_cal
    summary = []
    for d in dates:
        s = f'h2.{d[:4]}.{d[4:6]}.{d[6:]}'
        parts = {}
        for split in ('held-in-calib', 'held-in-minival', 'held-out-calib'):
            p = src / f'sub-T5-{split}/sub-T5-{split}_ses-{d}.nwb'
            if p.exists():
                parts[split] = read(p)
        # session z-score from every bin the session recorded (neural data only, no labels)
        allx = np.concatenate([v[0] for v in parts.values()])
        mu, sd = allx.mean(0), allx.std(0)
        sd[sd < 1e-6] = 1.0
        cut = {}
        for split, (x, ts, tr) in parts.items():
            z = (x - mu) / sd
            cut[split] = [(z[(ts >= a) & (ts < b)], c, k, bl) for a, b, c, k, bl in tr]
        if 'held-in-calib' in cut:
            cal = d in held_in[:n_cal]
            c = cut['held-in-calib']
            if cal:
                train = [t for i, t in enumerate(c) if i % 5 != 4]
                val = [t for i, t in enumerate(c) if i % 5 == 4] + cut.get('held-in-minival', [])
            else:
                train = c[0::2]
                val = c[1::2] + cut.get('held-in-minival', [])
        else:
            cal, train, val = False, [], cut['held-out-calib']
        (out / s).mkdir(parents=True, exist_ok=True)
        if train:
            write(out / s / 'data_train.hdf5', train, s)
        write(out / s / 'data_val.hdf5', val, s)
        summary.append((s, 'calibration' if cal else 'deployment', len(train), len(val)))
        print(*summary[-1], flush=True)
    return summary


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
