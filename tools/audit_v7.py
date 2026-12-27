"""Recompute V7 predictions, validation decisions and paired V6 differences."""
import argparse
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy import io, sparse, linalg

if __package__:
    from . import audit_v4 as a, audit_v5 as common, audit_v6 as prev
else:
    import audit_v4 as a
    import audit_v5 as common
    import audit_v6 as prev

ROOT, KEYS = a.ROOT, a.KEYS
BLOCKS = (*prev.BLOCKS, 'v7')
ARMS = ('no_local', 'old_cold', 'old_seen')


def check_cold(x, y, query, before, after):
    """Independently reconstruct the entire new cold-label correction."""
    count = y.sum(axis=0)
    cold = count == 0
    if not cold.any():
        return
    n = len(y)
    x, q = ((v != 0).astype(float).tocsr() for v in (x, query))

    def normalize(m):
        return sparse.diags(1/np.sqrt(m.sum(axis=1).A1.clip(min=1))) @ m

    u, v = normalize(x), normalize(q)
    alpha = linalg.solve((u@u.T).toarray()**2 + .2*np.eye(n), y.sum(axis=1), assume_a='pos')
    cardinality = ((v@u.T).toarray()**2) @ alpha
    f = x.sum(axis=0).A1[:, None]
    evidence = (x.T@y-f*count/n).clip(min=0) / np.sqrt((1+f)*(1+count))
    labels = np.flatnonzero(~cold)[before[:, ~cold].argmax(axis=1)]
    coverage = (.01+(q@evidence)[np.arange(len(labels)), labels])/(.01+q@evidence.max(axis=1))
    factor = (.05+cardinality.clip(min=0))**.75 / coverage**.25
    base = before[:, cold]*(n+2)
    a.check(np.all((base >= 0) & (base < 1)) and np.all(np.ptp(base, axis=1) == 0), 'V6 cold range')
    odds = base/(1-base)*factor[:, None]
    a.close(after[:, cold], (odds/(1+odds))/(n+2), 'cardinality and coverage')


def collect(folder):
    fits, controls, coverage, validation, overlap = [], [], [], [], []
    for ds in a.DATA:
        data = io.loadmat(ROOT/'data'/f'{ds}.mat', variable_names=['X', 'Y'])
        x, y = data['X'], data['Y'].astype(bool)
        groups = a.feature_groups(x)
        unique = set()
        for block in BLOCKS:
            protocol = ROOT/'protocol'/('' if block == 'main' else block)
            p = np.loadtxt(protocol/f'{ds}.csv', delimiter=',', dtype=int)-1
            a.check(p.shape == (len(y), 5) and
                    np.all(np.sort(p, axis=0) == np.arange(len(y))[:, None]), 'permutations')
            for j, perm in enumerate(p.T, 1):
                if block == 'v7':
                    expected = np.random.default_rng(103000+j).permutation(len(y))
                    a.check(np.array_equal(perm, expected), 'V7 seed mismatch')
                path = folder/'predictions'/f'{ds}_{block}_{j}.mat'
                z = io.loadmat(path, simplify_cells=True)
                train, val, test, metrics, within = common.check_record(z, path, y, perm)
                unique.add(tuple(sorted(z['T'])))
                key = dict(dataset=ds, block=block, split=j)
                s, rule, old = z['S'], z['rule'], metrics
                if ds == 'medical':
                    e = z['extra']
                    counts = train.sum(axis=0)
                    a.check(z['recipe'] == 'tail7' and np.array_equal(e['count'], counts), 'train counts')
                    cold = counts == 0
                    before = e['previous']
                    old = a.evaluate(test, before, e['previousRule'])
                    for k, scores, old_scores, yy in [('J', e['validation'], e['previousValidation'], val),
                                                      ('T', s, before, test)]:
                        check_cold(x[z['I'].astype(int)-1], train, x[z[k].astype(int)-1], old_scores, scores)
                        current, valid = a.auc_by_row(yy.T, scores.T)
                        baseline, _ = a.auc_by_row(yy.T, old_scores.T)
                        for tag, band in [('0', cold), ('1-2', (counts > 0) & (counts < 3)),
                                          ('3-4', (counts >= 3) & (counts < 5)), ('5+', counts >= 5)]:
                            ok = band & valid
                            coverage.append(dict(**key, partition=k, positives=tag, valid_labels=ok.sum(),
                                                 total_valid=valid.sum(), v6_sum=baseline[ok].sum(),
                                                 v7_sum=current[ok].sum(),
                                                 delta=(current[ok]-baseline[ok]).sum()/valid.sum()))
                    for version, score, setting in [('v6', e['previousValidation'], e['previousRule']),
                                                    ('v7', e['validation'], rule)]:
                        quality = prev.calibration(train, val, score, setting)
                        validation.append(dict(**key, version=version, quality=quality,
                                               **a.five(a.evaluate(val, score, setting))))
                    a.close(quality, z['quality'], 'V7 calibration')
                    arms = [e['globalOnly'], np.where(cold, before, s), np.where(cold, s, before)]
                    for tag, score in zip(ARMS, arms):
                        controls.append(dict(**key, control=tag, **a.five(a.evaluate(test, score, rule))))
                elif ds == 'yeast':
                    prev.audit_one(path, ds, block, j, y, perm)
                fit = dict(**key, recipe=z['recipe'], **a.five(metrics), **dict(zip('ABC', within)),
                           validation=z['quality'], fit_cpu_s=z['fitTime'], predict_cpu_s=z['predictTime'])
                fit.update({'v6_'+k: float(old[k]) for k in KEYS})
                fits.append(fit)
                overlap.append(a.check_overlap(path, ds, block, j, groups, y))
        a.check(len(unique) == 35, 'repeated test set')
        print('Audited', ds, flush=True)
    for key, rows in [('fits', fits), ('controls', controls), ('coverage', coverage),
                      ('validation', validation), ('overlap', overlap)]:
        a.save(folder/(key+'.csv'), rows)


def summarize(folder):
    fits = common.indexed(folder/'fits.csv')
    raw = a.load(folder/'controls.csv')
    controls = {(r['dataset'], r['block'], int(r['split']), r['control']): r for r in raw}
    v6 = common.indexed(ROOT/'results/v6/fits.csv')
    refs = {r['dataset']: r for r in a.load(ROOT/'protocol/table_iii.csv')}
    a.check(len(fits) == 210 and len(raw) == len(controls) == 105, 'incomplete V7 fits')
    for key, r in fits.items():
        if key[1] in prev.BLOCKS:
            a.close([float(r['v6_'+k]) for k in KEYS], [float(v6[key][k]) for k in KEYS],
                    f'V6 published control {key}')
        if key[0] != 'medical':
            a.close([float(r['v6_'+k]) for k in KEYS], [float(r[k]) for k in KEYS], 'fixed recipe')
        a.check(all(float(r[k]) >= m-a.EPS for k, m in zip('ABC', [.75, 2/3, .75])), 'support')
    scores, paired = [], []
    for block in (*BLOCKS, 'previous30', 'all35'):
        groups = BLOCKS if block == 'all35' else prev.BLOCKS if block == 'previous30' else (block,)
        for ds in a.DATA:
            ids = [(ds, b, j) for b in groups for j in range(1, 6)]
            for k in KEYS:
                x = [float(fits[i][k]) for i in ids]
                ref = [float(fits[i]['v6_'+k]) for i in ids]
                paper = float(refs[ds]['auc' if k == 'auc_label' else k])
                header = dict(block=block, dataset=ds, metric=k)
                scores.append(dict(**header, splits=len(x), paper=paper, mean=mean(x), sd=stdev(x),
                                   v6=mean(ref), delta_v6=mean(x)-mean(ref), delta_paper=mean(x)-paper,
                                   passed=int(mean(x) >= paper), splits_passed=sum(v >= paper for v in x)))
                if ds == 'medical':
                    for tag in ['v6', *ARMS]:
                        base = ref if tag == 'v6' else [float(controls[(*i, tag)][k]) for i in ids]
                        gains = [u-v for u, v in zip(x, base)]
                        paired.append(dict(**header, control=tag, mean=mean(x), reference=mean(base),
                                           delta=mean(gains), paired_sd=stdev(gains),
                                           wins=sum(d > a.EPS for d in gains),
                                           ties=sum(abs(d) <= a.EPS for d in gains),
                                           losses=sum(d < -a.EPS for d in gains)))
        for auc in ('auc', 'auc_label'):
            sub = [r for r in scores if r['block'] == block and r['metric'] in ('acc', auc, 'macro', 'micro')]
            a.check(len(sub) == 24, 'incomplete comparisons')
            print(block, auc, sum(r['passed'] for r in sub), '/24',
                  [(r['dataset'], r['metric'], round(r['mean'], 5)) for r in sub if not r['passed']])
    a.save(folder/'summary.csv', scores)
    a.save(folder/'comparisons.csv', paired)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', type=Path, default=ROOT/'results/v7')
    parser.add_argument('--summary-only', action='store_true')
    parser.add_argument('--refits', action='store_true', help='Also audit 80% deployment refits')
    args = parser.parse_args()
    if args.refits and args.summary_only:
        parser.error('--refits requires raw prediction records')
    if not args.summary_only:
        collect(args.directory)
    summarize(args.directory)
    if args.refits:
        common.refits(args.directory, BLOCKS)
