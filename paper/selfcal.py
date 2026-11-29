"""Safe self-calibration of a speech decoder across deployment sessions (chronological protocol).

For each deployment session j, in date order, using only information available at that time:
  1. Decode the session's unlabeled attempts (the `train` split's neural data; its labels are never read) with
     the current model.
  2. Admit a sentence as a training target only if its confidence (mean emitted-frame entropy) is below a
     threshold tau. tau is fixed from the calibration period so that the expected phoneme error of admitted
     pseudo-labels is <= alpha (empirical risk control on labelled calibration-period val data).
  3. Fine-tune the day input map (and optionally the GRU, small LR) on admitted pseudo-labels with CTC, anchored to
     the pre-update weights by L2.
  4. Do-no-harm gate (label-free): accept the update only if, on a held-out half of the unlabeled attempts, the
     adapted model is more confident (lower mean emitted entropy) AND its outputs stay consistent with the
     pre-update model's admitted outputs (edit-distance agreement >= kappa). Otherwise roll back.
  5. Score frozen / pre-update / post-update models on session j's val split (labels used only for scoring).
Reference arms: 'frozen' (no updates), 'supervised' (same update with the session's true train labels) and
'sup20' (only 20 labelled sentences per session: a brief clinical recalibration). 'naive' admits every
pseudo-label with no gate. 'selflex' additionally requires every decoded word to be a real pronunciation in the
CMU dictionary (decoder-independent evidence; see lexcheck.py). 'ask20' (exploratory, amendment A2) runs selflex,
but when the label-free session monitor fires (predicted PER > ASK_PER from a line fitted on calibration-period
sessions: PER ~ mean emitted entropy, as in monitor.py) it requests 20 labelled sentences for that session instead.

Environment overrides (amendment A2): SELFCAL_CFG (JSON dict merged into CFG), SELFCAL_MAXSESS (score only the first
N deployment sessions, for recipe tuning), SELFCAL_TAG (suffix for the output file).

Label-budget arms (amendment A3, exploratory): 'budK_everyM' uses K true labels on every M-th deployment session
(counting from the first) and makes no update on the others, so the decoder carries forward unchanged.

Usage: python -I paper/selfcal.py <checkpoint_dir> <method: selfcal|selflex|naive|supervised|sup20|ask20|budK_everyM> [device] [alpha]
Writes paper/selfcal_<method>.csv with one row per deployment session.
"""
import copy, csv, sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'paper'))
import model_io, t15, lexcheck

import os
TASK = os.environ.get('TASK', 't15')
N_CAL = int(os.environ.get('N_CAL', 15))
N_SUP_FEW = 20
GATED = ('selfcal', 'selflex', 'ask20')
ASK_PER = 0.2
CFG = dict(alpha=0.10, lr_map=3e-4, lr_gru=1e-5, epochs=3, anchor=1.0, bs=16, kappa=0.85, update_gru=True)
import json
CFG.update(json.loads(os.environ.get('SELFCAL_CFG', '{}')))


def decode(dec, xs, W, b):
    L = dec.logits(xs, W, b)
    return [t15.greedy(l) for l in L], np.array([t15.signals(l)['mean_entropy_emit'] for l in L])


def per(hyps, refs):
    return sum(t15.edit_distance(h, r) for h, r in zip(hyps, refs)) / max(1, sum(len(r) for r in refs))


def calibrate_tau(dec, alpha):
    """Largest entropy threshold whose admitted calibration-period val sentences have PER <= alpha."""
    ents, errs, lens, sess = [], [], [], []
    for i, s in enumerate(dec.sessions):
        val = [t for t in t15.load(s, 'val') if 'phonemes' in t]
        if not val:
            continue
        h, e = decode(dec, [dec.smooth(t['x']) for t in val], dec.W[i], dec.B[i])
        ee = [t15.edit_distance(a, t['phonemes']) for a, t in zip(h, val)]; ll = [len(t['phonemes']) for t in val]
        ents += list(e); errs += ee; lens += ll; sess.append((float(np.mean(e)), sum(ee) / sum(ll)))
    order = np.argsort(ents); ents, errs, lens = np.array(ents)[order], np.array(errs)[order], np.array(lens)[order]
    cum = np.cumsum(errs) / np.cumsum(lens)
    ok = np.flatnonzero(cum <= alpha)
    calibrate_tau.monitor = np.polyfit([m for m, _ in sess], [p for _, p in sess], 1)   # PER ~ a * entropy + b
    return float(ents[ok[-1]]) if len(ok) else float(ents[0]), float(len(ok) / len(ents))


def snapshot(dec):
    return {k: v.detach().clone() for k, v in dec.model.state_dict().items()}


def update(dec, W, b, xs, targets, cfg):
    """CTC fine-tune of the day map (and optionally the GRU) toward `targets`, anchored to the starting weights."""
    W = W.clone().to(dec.device).requires_grad_(True); b = b.clone().to(dec.device).requires_grad_(True)
    W0, b0 = W.detach().clone(), b.detach().clone()
    gru = [p for n, p in dec.model.named_parameters() if n.startswith('gru') or n.startswith('out')]
    g0 = [p.detach().clone() for p in gru]
    for p in dec.model.parameters():
        p.requires_grad_(False)
    groups = [dict(params=[W, b], lr=cfg['lr_map'])]
    if cfg['update_gru']:
        for p in gru:
            p.requires_grad_(True)
        groups.append(dict(params=gru, lr=cfg['lr_gru']))
    opt = torch.optim.Adam(groups)
    # cuDNN can only backpropagate through an RNN in training mode; keep updates deterministic by zeroing the GRU's
    # inter-layer dropout for the duration (our forward() never applies the day-layer dropout module).
    gru_dropout = dec.model.gru.dropout
    dec.model.gru.dropout = 0.0
    dec.model.train(True)
    idx = [k for k in range(len(xs)) if len(targets[k]) > 0]
    rng = np.random.default_rng(0)
    for _ in range(cfg['epochs']):
        perm = rng.permutation(idx)
        for i in range(0, len(perm), cfg['bs']):
            sel = perm[i:i + cfg['bs']]
            lp, lens = dec.forward([xs[k] for k in sel], W, b)
            tg = [torch.as_tensor(targets[k]) for k in sel]
            loss = F.ctc_loss(lp.transpose(0, 1).float().cpu(), torch.cat(tg), lens, torch.tensor([len(t) for t in tg]),
                              blank=0, reduction='mean', zero_infinity=True).to(dec.device)
            reg = ((W - W0) ** 2).mean() + ((b - b0) ** 2).mean()
            if cfg['update_gru']:
                reg = reg + sum(((p - q) ** 2).mean() for p, q in zip(gru, g0))
            (loss + cfg['anchor'] * reg).backward()
            opt.step(); opt.zero_grad()
    for p in dec.model.parameters():
        p.requires_grad_(False)
    dec.model.gru.dropout = gru_dropout
    dec.model.train(False)
    return W.detach().cpu(), b.detach().cpu()


if __name__ == '__main__':
    ck, method = sys.argv[1], sys.argv[2]
    device = sys.argv[3] if len(sys.argv) > 3 else ('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = dict(CFG, alpha=float(sys.argv[4]) if len(sys.argv) > 4 else CFG['alpha'])
    dec = model_io.Decoder(ck, device=device)
    frozen = model_io.Decoder(ck, device=device)
    ALL = t15.sessions()
    import os
    TEST = os.environ.get('SELFCAL_TEST')       # smoke test only: released model, tiny settings, 2 sessions
    if TEST:
        cfg.update(epochs=1)
        dec.sessions = dec.sessions[:2]; ALL = ALL[:N_CAL + 2]
    else:
        assert dec.sessions == ALL[:N_CAL], 'checkpoint must be the chronological (calibration-period) model'
    prons = lexcheck.lexicon() if method in ('selflex', 'ask20') else None
    tau, coverage = calibrate_tau(dec, cfg['alpha'])
    print(f'tau={tau:.4f} (admits {coverage:.0%} of calibration-period val at PER<={cfg["alpha"]}); cfg={cfg}', flush=True)
    mon_a, mon_b = calibrate_tau.monitor
    MAXS = int(os.environ.get('SELFCAL_MAXSESS', 10 ** 6))
    TAG = os.environ.get('SELFCAL_TAG', '')
    W, b = dec.W[N_CAL - 1].clone(), dec.B[N_CAL - 1].clone()
    out = ROOT / f'paper/{"" if TASK == "t15" else TASK + "_"}selfcal_{method}{TAG}{"_TEST" if TEST else ""}.csv'
    with out.open('w') as f:
        wr = csv.writer(f)
        wr.writerow(['session', 'idx', 'method', 'n_unlabeled', 'n_admitted', 'admitted_true_per', 'accepted',
                     'gate_agree', 'gate_ent_before', 'gate_ent_after', 'per_frozen', 'per_before', 'per_after', 'seconds',
                     'monitor_pred', 'asked'])
        for j, s in enumerate(ALL[N_CAL:N_CAL + MAXS], start=N_CAL):
            val = [t for t in t15.load(s, 'val') if 'phonemes' in t]
            unl = t15.load(s, 'train')
            if not val or not unl:
                continue
            t0 = time.time()
            xv = [dec.smooth(t['x']) for t in val]; refs = [t['phonemes'] for t in val]
            xu = [dec.smooth(t['x']) for t in unl]
            per_frozen = per(decode(frozen, xv, frozen.W[N_CAL - 1], frozen.B[N_CAL - 1])[0], refs)
            per_before = per(decode(dec, xv, W, b)[0], refs)
            half = np.arange(len(xu)) % 2 == 0          # A: used to update; B: held out for the label-free gate
            hyp, ent = decode(dec, xu, W, b)
            pred = float(mon_a * ent.mean() + mon_b)                        # label-free monitor (current model)
            asked = int(method == 'ask20' and pred > ASK_PER)
            if method.startswith('bud'):                                    # label budget: K labels every M sessions
                K, M = (int(v) for v in method[3:].split('_every'))
                asked = int((j - N_CAL) % M == 0)
                adm = np.flatnonzero(half)[:K] if asked else np.array([], int); targets = [t['phonemes'] for t in unl]
            elif method in ('supervised', 'sup20') or asked:                                # reference arms: true labels
                adm = np.flatnonzero(half)[:N_SUP_FEW if method in ('sup20', 'ask20') else None]; targets = [t['phonemes'] for t in unl]
            else:
                ok = np.ones(len(xu), bool) if method == 'naive' else ent <= tau
                if method in ('selflex', 'ask20'):        # (fixed after E15: ask20 ran without this filter)
                    ok &= np.array([lexcheck.lex_rate(h, prons)[0] == 1.0 for h in hyp])
                adm = np.flatnonzero(half & ok)
                targets = hyp
            # evaluation-only bookkeeping: how wrong were the admitted pseudo-labels? (labels read for reporting)
            adm_per = per([targets[k] for k in adm], [unl[k]['phonemes'] for k in adm]) if len(adm) else float('nan')
            state = snapshot(dec)
            accepted, agree, e_before, e_after = 0, float('nan'), float('nan'), float('nan')
            if len(adm):
                W2, b2 = update(dec, W, b, [xu[k] for k in adm], [targets[k] for k in adm], cfg)
                if method in GATED and not asked:
                    hb = np.flatnonzero(~half)
                    h_new, e_new = decode(dec, [xu[k] for k in hb], W2, b2)
                    agree = 1 - per(h_new, [hyp[k] for k in hb])          # consistency with pre-update outputs
                    e_before, e_after = float(ent[hb].mean()), float(e_new.mean())
                    accepted = int(e_after < e_before and agree >= cfg['kappa'])
                else:
                    accepted = 1
                if accepted:
                    W, b = W2, b2
                else:
                    dec.model.load_state_dict(state)               # roll back the GRU too
            per_after = per(decode(dec, xv, W, b)[0], refs)
            wr.writerow([s, j, method, len(unl), len(adm), round(adm_per, 4), accepted, round(agree, 4),
                         round(e_before, 4), round(e_after, 4), round(per_frozen, 4),
                         round(per_before, 4), round(per_after, 4), round(time.time() - t0), round(pred, 4), asked]); f.flush()
            print(j, s, f'frozen={per_frozen:.3f} before={per_before:.3f} after={per_after:.3f} admitted={len(adm)} '
                        f'adm_PER={adm_per:.3f} accepted={accepted} monitor={pred:.3f} asked={asked}', flush=True)
