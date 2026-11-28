"""Development on held-in days only. Chooses every free parameter and writes trust/frozen.json.

Forward chaining: for each k, fit on the first k held-in days and score every later held-in calib block.
Held-out files are never opened here (data.blocks is called only with held-in splits).
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).parent))
from data import blocks, ROOT
from core import Decoder, Scorer, SCORES, r2, triage

ALPHAS = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
TAUS = [2.0, 3.0, 5.0, 8.0, float('inf')]


def by_day(bs):
    days = sorted({b.day for b in bs})
    return days, {d: [b for b in bs if b.day == d] for d in days}


def choose_alpha(calib):
    days, g = by_day(calib)
    res = {}
    for a in ALPHAS:
        vals = []
        for d in days:
            dec = Decoder([b for e in days if e != d for b in g[e]], a)
            vals += [r2(b.target[b.mask], dec.predict(b, renorm=True)[b.mask]) for b in g[d]]   # deployed decoder
        res[a] = float(np.mean(vals))
        print('alpha', a, res[a], flush=True)
    return max(res, key=res.get), res


def forward(calib, alpha):
    days, g = by_day(calib)
    rows = []
    for k in range(1, len(days)):
        train = [b for d in days[:k] for b in g[d]]
        dec = Decoder(train, alpha)
        sc = Scorer(dec, train)
        for d in days[k:]:
            for b in g[d]:
                y = b.target[b.mask]
                row = dict(k=k, day=d, block=b.name, r2=r2(y, dec.predict(b)[b.mask]), **sc.scores(b))
                for tau in TAUS:
                    for rn in (False, True):
                        p, nd = triage(dec, train, b, tau, rn)
                        row[f'triage_{tau}_{int(rn)}'] = r2(y, p[b.mask])
                        row[f'ndrop_{tau}'] = nd
                rows.append(row)
                print(k, d, b.name[-20:], round(row['r2'], 3), flush=True)
    return rows


def run(ds):
    calib = blocks(ds, ['held-in-calib'])
    minival = blocks(ds, ['held-in-minival'])
    alpha, alpha_cv = choose_alpha(calib)
    rows = forward(calib, alpha)
    r = np.array([x['r2'] for x in rows])
    dep = np.array([x['triage_inf_1'] for x in rows])     # deployed decoder: all channels, label-free re-normalisation
    corr = {s: float(spearmanr([x[s] for x in rows], r)[0]) for s in SCORES + ['days_elapsed']}
    corr_dep = {s: float(spearmanr([x[s] for x in rows], dep)[0]) for s in SCORES + ['days_elapsed']}
    configs = {f'{t}_{rn}': float(np.mean([x[f'triage_{t}_{rn}'] for x in rows])) for t in TAUS for rn in (0, 1)}
    full = Decoder(calib, alpha)
    within = {b.name: r2(b.target[b.mask], full.predict(b)[b.mask]) for b in minival}
    return dict(alpha=alpha, alpha_cv=alpha_cv, dev_rows=rows, dev_spearman_frozen=corr, dev_spearman_deployed=corr_dep, triage_dev_mean_r2=configs,
                within_day_minival_r2=within, n_dev_pairs=len(rows))


if __name__ == '__main__':
    out = {ds: run(ds) for ds in ('h1', 'm1')}
    h = out['h1']
    best = max(h['triage_dev_mean_r2'], key=h['triage_dev_mean_r2'].get)
    tau, rn = best.rsplit('_', 1)
    target = 'triage_' + best                                            # R2 of the deployed (dev-best) decoder
    rows = h['dev_rows']
    y = np.array([q[target] for q in rows])
    dev_corr = {s: float(spearmanr([q[s] for q in rows], y)[0]) for s in SCORES + ['days_elapsed']}
    primary = min(SCORES, key=lambda s: dev_corr[s])                      # most negative association with deployed R2
    x = np.array([q[primary] for q in rows])
    slope, icpt = np.polyfit(x, y, 1)
    xd = np.array([q['days_elapsed'] for q in rows]); sd, idd = np.polyfit(xd, y, 1)
    frozen = dict(
        rule='Deployed decoder = triage config with highest mean H1 dev R2. Primary score = most negative pooled Spearman with the deployed decoder R2 over H1 held-in forward-chaining pairs. '
             'Triage config = highest mean H1 dev R2. Both are applied unchanged to H1 held-out and to M1 held-out.',
        deployed=target, dev_spearman_deployed=dev_corr, primary_score=primary, triage_tau=float(tau), triage_renorm=bool(int(rn)),
        h1_map=dict(slope=float(slope), intercept=float(icpt)), h1_days_map=dict(slope=float(sd), intercept=float(idd)),
        alpha={ds: out[ds]['alpha'] for ds in out}, random_draws=200, seed=20261128)
    (ROOT / 'trust/development.json').write_text(json.dumps(out, indent=1))
    (ROOT / 'trust/frozen.json').write_text(json.dumps(frozen, indent=1))
    print(json.dumps(frozen, indent=1))
    for ds in out:
        print(ds, 'spearman frozen', out[ds]['dev_spearman_frozen'])
        print(ds, 'spearman deployed', out[ds]['dev_spearman_deployed'])
        print(ds, 'triage', out[ds]['triage_dev_mean_r2'])
        print(ds, 'minival', np.mean(list(out[ds]['within_day_minival_r2'].values())))
