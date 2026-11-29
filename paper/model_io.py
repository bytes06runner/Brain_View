"""Load an official-format T15 GRU checkpoint safely (tensors only) and run it with any input map."""
import sys
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F, yaml

ROOT = Path(__file__).resolve().parents[1]
import os
sys.path.insert(0, str(Path(os.environ.get('NEJM_REPO', ROOT / 'data/nejm-brain-to-text')) / 'model_training'))
from rnn_model import GRUDecoder
from data_augmentations import gauss_smooth

SAFE = [np._core.multiarray.scalar, (np._core.multiarray.scalar, 'numpy.core.multiarray.scalar'), np.dtype,
        type(np.dtype('float64')), type(np.dtype('float32'))]


class Decoder:
    def __init__(self, ckpt_dir, device='cpu'):
        ckpt_dir = Path(ckpt_dir)
        self.args = yaml.safe_load((ckpt_dir / 'args.yaml').read_text())
        m, d = self.args['model'], self.args['dataset']
        self.sessions = list(d['sessions'])
        self.tf = d['data_transforms']
        self.model = GRUDecoder(neural_dim=m['n_input_features'], n_units=m['n_units'], n_days=len(self.sessions),
                                n_classes=d['n_classes'], rnn_dropout=m['rnn_dropout'],
                                input_dropout=m['input_network']['input_layer_dropout'], n_layers=m['n_layers'],
                                patch_size=m['patch_size'], patch_stride=m['patch_stride'])
        with torch.serialization.safe_globals(SAFE):
            ck = torch.load(ckpt_dir / 'best_checkpoint', map_location='cpu', weights_only=True)
        self.model.load_state_dict({k.replace('module.', '').replace('_orig_mod.', ''): v for k, v in ck['model_state_dict'].items()})
        self.model.eval().to(device)
        self.device = device
        self.W = torch.stack([p.detach() for p in self.model.day_weights]).cpu()
        self.B = torch.stack([p.detach() for p in self.model.day_biases]).cpu()
        self.meta = {k: (float(v) if not hasattr(v, 'keys') else None) for k, v in ck.items() if 'state_dict' not in k}

    def smooth(self, x):
        return gauss_smooth(inputs=torch.from_numpy(x)[None], device='cpu', smooth_kernel_std=self.tf['smooth_kernel_std'],
                            smooth_kernel_size=self.tf['smooth_kernel_size'], padding='valid')[0]

    def forward(self, xs, W, b):
        """xs: list of smoothed (T, n_features) tensors -> padded log-probs (B, L, n_classes), lengths."""
        md = self.model
        T = max(len(x) for x in xs)
        X = torch.zeros(len(xs), T, xs[0].shape[1])
        for i, x in enumerate(xs):
            X[i, :len(x)] = x
        X = X.to(self.device)
        h = md.day_layer_activation(X @ W.to(self.device) + b.to(self.device))
        h = h.unsqueeze(1).permute(0, 3, 1, 2).unfold(3, md.patch_size, md.patch_stride).squeeze(2).permute(0, 2, 3, 1)
        h = h.reshape(len(xs), h.size(1), -1)
        out, _ = md.gru(h, md.h0.expand(md.n_layers, len(xs), md.n_units).contiguous())
        lens = torch.tensor([(len(x) - md.patch_size) // md.patch_stride + 1 for x in xs])
        return F.log_softmax(md.out(out), -1), lens

    def logits(self, xs, W, b, bs=16):
        res = []
        with torch.no_grad():
            for i in range(0, len(xs), bs):
                lp, lens = self.forward(xs[i:i + bs], W, b)
                lp = lp.float().cpu().numpy()
                res += [lp[k, :L] for k, L in enumerate(lens.tolist())]
        return res
