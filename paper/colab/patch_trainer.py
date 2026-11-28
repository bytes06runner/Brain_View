"""Auditable edits to the official rnn_trainer.py (commit 980a5b7). Each edit asserts its target occurs exactly as expected.

1-3  resume: allow existing output dirs; start the batch counter and dataset length at args.start_batch
4    official bug: save_all_val_steps passes 2 args to save_model_checkpoint(path, PER, loss)
5-9  mixed precision on GPUs without native bf16 (e.g. T4): args.amp_dtype='fp16' uses float16 autocast with a
     GradScaler. With amp_dtype unset/'bf16' the scaler is disabled and every call is a no-op, so the official
     bf16 path is unchanged.
"""
import re

EDITS = [
    ("exist_ok=False", "exist_ok=True", 2),
    ("n_batches = self.args['num_training_batches'],",
     "n_batches = self.args['num_training_batches'] - self.args.get('start_batch', 0),", 1),
    ("for i, batch in enumerate(self.train_loader):",
     "for i, batch in enumerate(self.train_loader, start=self.args.get('start_batch', 0)):", 1),
    ("checkpoint_batch_{i}', val_metrics['avg_PER'])",
     "checkpoint_batch_{i}', val_metrics['avg_PER'], val_metrics['avg_loss'])", 1),
    ("dtype = torch.bfloat16",
     "dtype = (torch.float16 if self.args.get('amp_dtype', 'bf16') == 'fp16' else torch.bfloat16)", 2),
    ("            loss.backward()",
     "            self.scaler.scale(loss).backward()\n            self.scaler.unscale_(self.optimizer)", 1),
    ("error_if_nonfinite = True", "error_if_nonfinite = not self.scaler.is_enabled()", 1),
    ("            self.optimizer.step()",
     "            self.scaler.step(self.optimizer)\n            self.scaler.update()", 1),
]


def patch(path):
    s = open(path).read()
    for old, new, n in EDITS:
        assert s.count(old) == n, (old, s.count(old))
        s = s.replace(old, new)
    # create the scaler right after the CTC loss is defined, with matching indentation
    m = re.search(r"\n([ \t]*)self\.ctc_loss = torch\.nn\.CTCLoss\(blank = 0, reduction = 'none', zero_infinity = False\)\n", s)
    assert m, 'ctc_loss line not found'
    ind = m.group(1)
    s = s[:m.end()] + (f"{ind}self.scaler = torch.amp.GradScaler('cuda', enabled = bool(self.args['use_amp']) and "
                       f"self.args.get('amp_dtype', 'bf16') == 'fp16')\n") + s[m.end():]
    open(path, 'w').write(s)
    return s


if __name__ == '__main__':
    import sys
    patch(sys.argv[1]); print('patched', sys.argv[1])
