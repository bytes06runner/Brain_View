"""Recompute both new mice's held-out neural readouts and warning endpoints."""
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / 'data/ibl'
REAL = HERE.parent / 'real'


def reconstruct(entry):
    session = Path(entry[1]).stem
    summary = json.loads((REAL / session / 'results.json').read_text())
    train = pd.read_csv(REAL / session / 'train_oof.csv')
    val = pd.read_csv(HERE / (session + '.csv'))
    saved = json.loads((HERE / (session + '.json')).read_text())
    rows = pd.concat((train, val), ignore_index=True)
    source = DATA / (session + '.h5')
    hashes = []
    with source.open('rb') as stream:
        while block := stream.read(8*1024**2):
            hashes.append(hashlib.md5(block).digest())
    assert source.stat().st_size == entry[0]
    assert entry[2].strip('"') == hashlib.md5(b''.join(hashes)).hexdigest()+'-'+str(len(hashes))
    with h5py.File(source) as f:
        s, u = (f['spikes/' + k][:] for k in ('timestamps', 'unit_index'))
        n = len(f['units/id'])
        trials = f['task_aligned_intervals/choice']
        idx = pd.Index(trials['trial_index'][:]).get_indexer(rows.trial)
        assert (idx >= 0).all() and len(np.unique(idx)) == len(idx)
        left = trials['start'][:][idx]
        right = trials['end'][:][idx]
        for split, trial_ids in [('train', train.trial), ('val', val.trial)]:
            domain = f['ts1_' + split + '_domain']
            starts, ends = trials['start'][:], trials['end'][:]
            eligible = np.zeros(len(starts), dtype=bool)
            for lo, hi in zip(domain['start'][:], domain['end'][:]):
                eligible |= (starts >= lo) & (ends <= hi)
            eligible_idx = np.flatnonzero(eligible)
            eligible_idx = eligible_idx[np.isin(trials['choice'][eligible_idx], [0, 1])]
            assert set(trial_ids) == set(trials['trial_index'][:][eligible_idx])
        np.testing.assert_array_equal(trials['choice'][np.sort(idx)][np.argsort(np.argsort(idx))], rows.choice)
        prior = pd.Series(f['trials/probability_left'][:], index=f['trials/trial_index'][:]).loc[rows.trial].to_numpy()
        subject = str(f['subject'].attrs['id'])
    _, _, c, feature = summary['chosen']
    matrix = []
    for lo, hi in zip(left, right):
        a, b = np.searchsorted(s, [lo, hi])
        bin_idx = np.searchsorted(np.linspace(lo, hi, 11), s[a:b], side='right') - 1
        counts = np.bincount(n * bin_idx + u[a:b], minlength=10*n).reshape(10, n)
        matrix.append({'one_second': counts.sum(axis=0), 'last_100ms': counts[-1], 'ten_bins': counts.ravel()}[feature])
    x = np.asarray(matrix, dtype=np.float32)
    y = rows.choice.to_numpy()
    nt = len(train)
    prob = np.empty(len(rows))
    def predict(fit, test):
        scale = StandardScaler().fit(x[fit])
        model = LogisticRegression(C=c, class_weight='balanced', solver='liblinear', random_state=0, max_iter=2000)
        model.fit(scale.transform(x[fit]), y[fit])
        prob[test] = model.predict_proba(scale.transform(x[test]))[:, 1]
    for fold in np.array_split(np.argsort(left[:nt]), 3):
        use = (right[:nt]+20 < left[fold].min()) | (left[:nt]-20 > right[fold].max())
        predict(np.flatnonzero(use), fold)
    predict(np.arange(nt), np.arange(nt,len(rows)))
    np.testing.assert_allclose(prob, rows.p1, atol=1e-7, rtol=0)
    # Sign of a one-feature binary logistic fit equals sign of the feature/outcome covariance.
    sign = np.sign(np.cov(logit(prior[:nt]), y[:nt])[0,1])
    features = np.stack([0.5-abs(prob-0.5), np.where(prob >= .5, -1, 1)*sign*np.round(logit(prior),12)], axis=1)
    errors = (prob >= .5) != y
    scale = StandardScaler().fit(features[:nt])
    risk = LogisticRegression(C=1).fit(scale.transform(features[:nt]), errors[:nt])
    score = risk.predict_proba(scale.transform(features[nt:]))[:,1]
    err = errors[nt:]
    records = {}
    for name, scores in [('confidence', features[nt:,0]), ('prior_opposition', features[nt:,1]), ('augmented', score)]:
        np.testing.assert_allclose(scores, val[name], atol=1e-7)
        # Pairwise win probability handles arbitrary ties exactly.
        diff = scores[err,None] - scores[~err]
        auc = np.mean((diff>0)+0.5*(diff==0))
        flagged = sorted(range(len(val)), key=lambda j: (-scores[j], val.trial.iloc[j]))[:(len(val)+3)//4]
        caught = int(err[flagged].sum())
        expected = saved['results'][name]
        assert abs(auc-expected['auc'])<1e-8
        assert (len(flagged), caught, int(err.sum())) == (expected['flagged'], expected['caught'], expected['errors'])
        records[name] = dict(auc=auc, flagged=len(flagged), caught=caught, precision=caught/len(flagged))
    return dict(session=session, subject=subject, units=n, train=nt, trials=len(val), errors=int(err.sum()), scores=records,
                validation_block_probability_counts={str(k):int(v) for k,v in zip(*np.unique(prior[nt:],return_counts=True))})


if __name__ == '__main__':
    selected = json.loads((HERE/'selected.json').read_text())
    qc = pd.read_csv(DATA/'upstream/ibl_brain_wide_bench_2026/data/bwm_qc.csv')
    subject = dict(zip(qc.eid, qc.subject_id))
    used = {w['subject'] for w in json.loads((REAL/'warnings.json').read_text())}
    used.update(w['subject'] for w in json.loads((REAL/'candidate_probes.json').read_text())['flagged'])
    expected = []
    for row in sorted(json.loads((HERE.parent/'eval_inventory.json').read_text())):
        mouse = subject[Path(row[1]).stem]
        if mouse in used:
            continue
        used.add(mouse)
        expected.append(row)
        if len(expected)==2:
            break
    assert expected == selected
    results = [reconstruct(row) for row in selected]
    (HERE/'verification.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results, indent=2))
