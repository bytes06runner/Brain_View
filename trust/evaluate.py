"""Score the frozen protocol on held-out FALCON blocks. Refuses to run if any preregistered file changed.

Writes trust/results.json (all endpoints) and trust/blocks.csv (one row per held-out block).
"""
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, binomtest
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# Amendment 1 (see protocol.md): data.py sorts spike times; preregistration.sha256 is kept as the original lock.
lines = (HERE / 'preregistration_amendment1.sha256').read_text().split('\n')[1:]
for ln in filter(None, lines):
    digest, name = ln.split()
    assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest, f'{name} changed after preregistration'

from data import blocks
from core import Decoder, Scorer, r2, triage, random_drop, channel_z

F = json.loads((HERE / 'frozen.json').read_text())
TAU, RN, SCORE = F['triage_tau'], F['triage_renorm'], F['primary_score']
rng = np.random.default_rng(F['seed'])


def perm_p(x, y, n=20000):
    """One-sided p for Spearman rho <= observed (negative association)."""
    obs = spearmanr(x, y)[0]
    y = np.asarray(y)
    null = np.array([spearmanr(x, rng.permutation(y))[0] for _ in range(n)])
    return float(obs), float((1 + (null <= obs).sum()) / (n + 1))


def partial_spearman(x, y, z):
    from scipy.stats import rankdata
    rx, ry, rz = map(rankdata, (x, y, z))
    res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)
    return float(np.corrcoef(res(rx), res(ry))[0, 1])


def run(ds):
    train = blocks(ds, ['held-in-calib'])
    test = blocks(ds, ['held-out-calib'])
    dec = Decoder(train, F['alpha'][ds])
    sc = Scorer(dec, train)
    rows, traces, zmap = [], {}, {}
    for b in test:
        y = b.target[b.mask]
        frozen = dec.predict(b)[b.mask]
        dep, ndrop = triage(dec, train, b, TAU, RN)
        renorm_only = dec.predict(b, renorm=True)[b.mask]
        rand = random_drop(dec, b, ndrop, RN, rng, F['random_draws']) if ndrop else np.array([r2(y, renorm_only)])
        # labelled reference: held-in + first half of this block (labels), scored on second half
        h = len(b.mask) // 2
        first = type(b)(b.dataset, b.split, b.day, b.name, b.spikes[:h], b.target[:h], b.mask[:h], b.times[:h])
        ref = Decoder(train + [first], F['alpha'][ds])
        second_mask = b.mask.copy(); second_mask[:h] = False
        y2 = b.target[second_mask]
        dep_full, _ = triage(dec, train, b, TAU, RN)
        row = dict(dataset=ds, day=b.day, block=b.name, bins=int(b.mask.sum()), dropped=int(ndrop),
                   r2_frozen=r2(y, frozen), r2_deployed=r2(y, dep[b.mask]), r2_renorm_only=r2(y, renorm_only),
                   r2_random_mean=float(rand.mean()), r2_random_p05=float(np.percentile(rand, 5)),
                   r2_random_p95=float(np.percentile(rand, 95)),
                   deployed_percentile_vs_random=float((rand < r2(y, dep[b.mask])).mean() * 100),
                   r2_labelled_ref_2nd_half=r2(y2, ref.predict(b, renorm=False)[second_mask]),
                   r2_deployed_2nd_half=r2(y2, dep_full[second_mask]),
                   **sc.scores(b))
        row['predicted_r2_rate_shift'] = F['h1_map']['intercept'] + F['h1_map']['slope'] * row[SCORE]
        row['predicted_r2_days'] = F['h1_days_map']['intercept'] + F['h1_days_map']['slope'] * row['days_elapsed']
        rows.append(row)
        zmap[b.name] = channel_z(train, b).round(3).tolist()
        k = slice(0, min(1500, int(b.mask.sum())))   # first 30 s of scored bins for display
        traces[b.name] = dict(true=y[k, :3].round(4).tolist(), frozen=frozen[k, :3].round(4).tolist(),
                              deployed=dep[b.mask][k, :3].round(4).tolist())
        print(ds, b.day, b.name[-22:], {q: round(row[q], 3) for q in ('r2_frozen', 'r2_deployed', 'r2_random_mean', SCORE)}, flush=True)

    # also the held-in channel z for context (each held-in block vs all held-in data)
    out = {}
    s = np.array([r[SCORE] for r in rows]); dep = np.array([r['r2_deployed'] for r in rows])
    days = np.array([r['days_elapsed'] for r in rows])
    out['n_blocks'] = len(rows); out['n_days'] = len(set(days))
    if len(rows) >= 4:
        rho, p = perm_p(s, dep)
        out['E1_spearman_block'] = dict(rho=rho, p_one_sided=p)
        dd = sorted(set(days))
        sm = [s[days == d].mean() for d in dd]; rm = [dep[days == d].mean() for d in dd]
        out['E1_spearman_day_mean'] = dict(rho=float(spearmanr(sm, rm)[0]), n=len(dd))
        out['E2_partial_spearman_given_days'] = partial_spearman(s, dep, days)
        out['E2_days_spearman'] = float(spearmanr(days, dep)[0])
    else:
        out['E1_spearman_block'] = dict(rho=float(spearmanr(s, dep)[0]), note='n<4, descriptive only')
        out['E2_days_spearman'] = float(spearmanr(days, dep)[0])
    if ds == 'h1':
        const = np.mean([q['triage_' + f"{TAU}_{int(RN)}"] for q in json.loads((HERE / 'development.json').read_text())['h1']['dev_rows']])
        out['E2_mae'] = dict(rate_shift_map=float(np.mean(np.abs([r['predicted_r2_rate_shift'] - r['r2_deployed'] for r in rows]))),
                             days_map=float(np.mean(np.abs([r['predicted_r2_days'] - r['r2_deployed'] for r in rows]))),
                             constant_dev_mean=float(np.mean(np.abs(const - dep))))
    gain = dep - np.array([r['r2_frozen'] for r in rows])
    out['E3_deployed_minus_frozen'] = dict(mean=float(gain.mean()), wins=int((gain > 0).sum()),
                                           p_sign=float(binomtest(int((gain > 0).sum()), len(gain)).pvalue))
    vs_rand = dep - np.array([r['r2_random_mean'] for r in rows])
    vs_ren = dep - np.array([r['r2_renorm_only'] for r in rows])
    out['E4_triage'] = dict(mean_vs_random=float(vs_rand.mean()), wins_vs_random=int((vs_rand > 0).sum()),
                            p_sign_vs_random=float(binomtest(int((vs_rand > 0).sum()), len(vs_rand)).pvalue),
                            mean_vs_renorm_only=float(vs_ren.mean()), wins_vs_renorm_only=int((vs_ren > 0).sum()),
                            mean_channels_dropped=float(np.mean([r['dropped'] for r in rows])),
                            median_percentile_vs_random=float(np.median([r['deployed_percentile_vs_random'] for r in rows])))
    lab = np.array([r['r2_labelled_ref_2nd_half'] for r in rows]); d2 = np.array([r['r2_deployed_2nd_half'] for r in rows])
    out['E6_labelled_reference'] = dict(mean_labelled=float(lab.mean()), mean_deployed=float(d2.mean()))
    out['means'] = {k: float(np.mean([r[k] for r in rows])) for k in ('r2_frozen', 'r2_deployed', 'r2_renorm_only', 'r2_random_mean')}
    return rows, out, traces, zmap


if __name__ == '__main__':
    allrows, res, viz = [], {}, {}
    for ds in ('h1', 'm1'):
        rows, out, traces, zmap = run(ds)
        allrows += rows; res[ds] = out; viz[ds] = dict(traces=traces, channel_z=zmap)
    (HERE / 'results.json').write_text(json.dumps(dict(frozen=F, results=res), indent=1))
    (HERE / 'viz.json').write_text(json.dumps(viz))
    with (HERE / 'blocks.csv').open('w') as fp:
        w = csv.DictWriter(fp, fieldnames=list(allrows[0])); w.writeheader(); w.writerows(allrows)
    print(json.dumps(res, indent=1))
