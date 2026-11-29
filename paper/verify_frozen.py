"""Independent re-computation of the frozen deployment result (E9), sharing no decoding code with model_io/t15.

Differences from the main pipeline:
- the network is run through the official GRUDecoder.forward(x, day_idx) rather than model_io's re-implementation;
- inputs are read straight from the HDF5 files with h5py;
- greedy CTC uses torch.unique_consecutive;
- edit distance is a separately written two-row Levenshtein.
Compares per-sentence edits with paper/chrono_frozen.csv.

Usage: .venv/bin/python -I paper/verify_frozen.py <checkpoint_dir> <t15_hdf5_root> <nejm_repo>
"""
import csv, os, sys
import h5py, numpy as np, torch, yaml

ck, root, repo = sys.argv[1:4]
sys.path.insert(0, os.path.join(repo, 'model_training'))
from rnn_model import GRUDecoder
from data_augmentations import gauss_smooth

args = yaml.safe_load(open(os.path.join(ck, 'args.yaml')))
m, d = args['model'], args['dataset']
net = GRUDecoder(neural_dim=m['n_input_features'], n_units=m['n_units'], n_days=len(d['sessions']), n_classes=d['n_classes'],
                 rnn_dropout=m['rnn_dropout'], input_dropout=m['input_network']['input_layer_dropout'], n_layers=m['n_layers'],
                 patch_size=m['patch_size'], patch_stride=m['patch_stride'])
safe = [np._core.multiarray.scalar, (np._core.multiarray.scalar, 'numpy.core.multiarray.scalar'), np.dtype,
        type(np.dtype('float64')), type(np.dtype('float32'))]
with torch.serialization.safe_globals(safe):
    state = torch.load(os.path.join(ck, 'best_checkpoint'), map_location='cpu', weights_only=True)['model_state_dict']
net.load_state_dict({k.replace('module.', '').replace('_orig_mod.', ''): v for k, v in state.items()})
net.eval()
torch.set_num_threads(4)


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[-1]


ref = {(r['session'], int(r['block']), int(r['trial'])): int(r['edits']) for r in csv.DictReader(open('paper/chrono_frozen.csv'))}
sessions = sorted(os.listdir(root))
n_cal = len(d['sessions'])
assert sessions[:n_cal] == list(d['sessions'])
tot = {'calibration': [0, 0], 'deployment': [0, 0]}
match = n = 0
tf = d['data_transforms']
for i, s in enumerate(sessions):
    path = os.path.join(root, s, 'data_val.hdf5')
    if not os.path.exists(path):
        continue
    day = i if i < n_cal else n_cal - 1
    with h5py.File(path, 'r') as f:
        for key in f:
            g = f[key]
            x = torch.from_numpy(g['input_features'][:].astype(np.float32))[None]
            y = g['seq_class_ids'][:int(g.attrs['seq_len'])].tolist()
            with torch.no_grad():
                x = gauss_smooth(inputs=x, device='cpu', smooth_kernel_std=tf['smooth_kernel_std'],
                                 smooth_kernel_size=tf['smooth_kernel_size'], padding='valid')
                k = torch.unique_consecutive(net(x, torch.tensor([day]))[0].argmax(-1))
            hyp = k[k != 0].tolist()
            e = lev(hyp, y)
            per = 'calibration' if i < n_cal else 'deployment'
            tot[per][0] += e; tot[per][1] += len(y)
            match += e == ref[(s, int(g.attrs['block_num']), int(g.attrs['trial_num']))]; n += 1
for p, (e, L) in tot.items():
    print(p, 'PER', round(e / L, 4))
print(f'sentences {n}; identical edits to chrono_frozen.csv: {match}/{n}')
