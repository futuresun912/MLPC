"""Audit data-only V6, its matched controls and the separate lexicon arm.

Run after run_v6, optionally with --refits after refit_development_v6.
Use --summary-only to regenerate the published means from small public CSVs.
"""
import argparse
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy import io

if __package__:
    from . import audit_v4 as a, audit_v5 as prev
else:
    import audit_v4 as a
    import audit_v5 as prev

ROOT, KEYS = a.ROOT, a.KEYS
BLOCKS = (*prev.BLOCKS, 'v6')
ARMS = {'medical': ['no_local', 'fixed_tail5', 'lexicon'],
        'yeast': ['no_local', 'no_link', 'no_pool']}


def calibration(train, val, s, rule):
    """Check the chosen threshold against the complete validation grid."""
    a.check(bool(rule['atleastone']) == train.any(axis=1).all(), 'force flag')
    a.check(s.shape == val.shape and np.isfinite(s).all(), 'validation scores')
    freq = train.mean(axis=0)+.01
    prior = freq/freq.mean()

    def value(h):
        tp, totals = h & val, h.astype(int)+val
        acc = (tp.sum(axis=1)/(h | val).sum(axis=1).clip(min=1)).mean()
        macro = (2*tp.sum(axis=0)/totals.sum(axis=0).clip(min=1)).mean()
        micro = 2*tp.sum()/max(1, totals.sum())
        return acc+macro+micro

    ranks = []
    for alpha in [0., .2, .4]:
        for b in [*range(2, 21), 22, 24, 26]:
            candidate = dict(threshold=(b/40)*prior**alpha, atleastone=rule['atleastone'])
            ranks.append((b/40, alpha, value(a.decide(s, candidate))))
    a.check(any(b == rule['base'] and alpha == rule['alpha'] for b, alpha, _ in ranks), 'grid')
    a.close(rule['threshold'], rule['base']*prior**rule['alpha'], 'calibrated threshold')
    a.close(value(a.decide(s, rule)), max(t[2] for t in ranks), 'optimal validation objective')
    return a.quality(a.evaluate(val, s, rule))


def audit_one(path, ds, block, j, y, perm):
    z = io.loadmat(path, simplify_cells=True)
    train, val, test, metrics, zeros = prev.check_record(z, path, y, perm)
    key = dict(dataset=ds, block=block, split=j)
    fit = dict(**key, recipe=z['recipe'], **a.five(metrics), **dict(zip('ABC', zeros)),
               validation=z['quality'], fit_cpu_s=z['fitTime'], predict_cpu_s=z['predictTime'])
    s, rule = z['S'], z['rule']
    ref, old, controls, coverage = metrics, s, [], []
    if ds in ARMS:
        extra = z['extra']
        before = extra['before']
        old = before['S']
        ref = a.evaluate(test, old, before['rule'])
        a.close(calibration(train, val, extra['validation'], rule), z['quality'], 'validation quality')
        arms = {'no_local': (extra['globalOnly'], rule)}
        if ds == 'medical':
            a.check(z['recipe'] == 'tail6', 'unexpected medical recipe')
            u = extra['lexicon']
            calibration(train, val, u['validation'], u['rule'])
            a.check(np.array_equal(a.decide(u['S'], u['rule']), u['H']), 'metadata decisions')
            arms.update(fixed_tail5=(extra['plain5'], rule), lexicon=(u['S'], u['rule']))
            cold = ~train.any(axis=0)
            if cold.any():
                a.check(np.all(np.ptp(s[:, cold], axis=1) == 0), 'distinct unseen scores')
            common = train.sum(axis=0) >= 3
            a.close(s[:, common], extra['plain5'][:, common], 'common-label scores')
        else:
            a.check(z['recipe'] == 'yeast6', 'unexpected yeast recipe')
            y64 = train.astype(np.int64)
            n = y64.sum(axis=0)
            mu = y64.mean(axis=0)
            parents = ((y64.T@y64 > .95*n) & (mu < .04) & (n >= 5)
                       & (mu[:, None] > .1) & (mu[:, None] < .8))
            a.check(np.array_equal(parents, extra['parents']), 'training implication graph')
            predicted = extra['noLink'].copy()
            for i in np.flatnonzero(parents.any(axis=0)):
                col = parents[:, i]
                predicted[:, i] += .12*(extra['noLink'][:, col].min(axis=1)-mu[col].min())
            a.close(s, predicted, 'implication correction')
            arms.update(no_link=(extra['noLink'], rule), no_pool=(extra['noPool'], rule))
        for arm, (score, decision) in arms.items():
            controls.append(dict(**key, control=arm, **a.five(a.evaluate(test, score, decision))))
    fit.update({'v5_'+k: float(ref[k]) for k in KEYS})
    if ds in ('medical', 'yeast', 'genbase'):
        counts = train.sum(axis=0)
        now, valid = a.auc_by_row(test.T, s.T)
        previous, _ = a.auc_by_row(test.T, old.T)
        for tag, active in [('0', counts == 0), ('1-2', (counts > 0) & (counts < 3)),
                            ('3-4', (counts >= 3) & (counts < 5)), ('5+', counts >= 5)]:
            ok = active & valid
            coverage.append(dict(**key, positives=tag, valid_labels=ok.sum(), total_valid=valid.sum(),
                                 v5_sum=previous[ok].sum(), v6_sum=now[ok].sum(),
                                 v6_auc_error=(1-now[ok]).sum()/valid.sum()))
    return fit, controls, coverage


def collect(folder):
    fits, controls, coverage, overlap = [], [], [], []
    for ds in a.DATA:
        data = io.loadmat(ROOT/'data'/f'{ds}.mat', variable_names=['X', 'Y'])
        labels = data['Y'].astype(bool)
        groups = a.feature_groups(data['X'])
        for block in BLOCKS:
            protocol = ROOT/'protocol'/('' if block == 'main' else block)
            p = np.loadtxt(protocol/f'{ds}.csv', delimiter=',', dtype=int)-1
            a.check(p.shape == (len(labels), 5) and
                    np.all(np.sort(p, axis=0) == np.arange(len(labels))[:, None]), 'permutations')
            for j, perm in enumerate(p.T, 1):
                if block == 'v6':
                    expected = np.random.default_rng(88000+j).permutation(len(labels))
                    a.check(np.array_equal(perm, expected), 'V6 seed mismatch')
                path = folder/'predictions'/f'{ds}_{block}_{j}.mat'
                fit, ctrl, cov = audit_one(path, ds, block, j, labels, perm)
                fits.append(fit)
                controls.extend(ctrl)
                coverage.extend(cov)
                overlap.append(a.check_overlap(path, ds, block, j, groups, labels))
        print('Audited', ds, flush=True)
    for key, rows in [('fits', fits), ('controls', controls), ('coverage', coverage), ('overlap', overlap)]:
        a.save(folder/(key+'.csv'), rows)


def summarize(folder):
    fits = prev.indexed(folder/'fits.csv')
    raw = a.load(folder/'controls.csv')
    controls = {(r['dataset'], r['block'], int(r['split']), r['control']): r for r in raw}
    v5 = prev.indexed(ROOT/'results/v5/fits.csv')
    refs = {r['dataset']: r for r in a.load(ROOT/'protocol/table_iii.csv')}
    a.check(len(fits) == 180 and len(raw) == len(controls) == 180, 'incomplete V6 fits')
    for key, r in fits.items():
        if key[1] in prev.BLOCKS:
            a.close([float(r['v5_'+k]) for k in KEYS], [float(v5[key][k]) for k in KEYS],
                    f'V5 published control {key}')
        a.check(all(float(r[k]) >= m-a.EPS for k, m in zip('ABC', [.75, 2/3, .75])), 'support')
    scores, paired = [], []
    for block in (*BLOCKS, 'previous25', 'all30'):
        groups = BLOCKS if block == 'all30' else prev.BLOCKS if block == 'previous25' else (block,)
        for ds in a.DATA:
            ids = [(ds, b, j) for b in groups for j in range(1, 6)]
            for k in KEYS:
                x = [float(fits[i][k]) for i in ids]
                ref = [float(fits[i]['v5_'+k]) for i in ids]
                paper = float(refs[ds]['auc' if k == 'auc_label' else k])
                header = dict(block=block, dataset=ds, metric=k)
                scores.append(dict(**header, splits=len(x), paper=paper, mean=mean(x), sd=stdev(x),
                                   v5=mean(ref), delta_v5=mean(x)-mean(ref), delta_paper=mean(x)-paper,
                                   passed=int(mean(x) >= paper), splits_passed=sum(v >= paper for v in x)))
                if ds in ARMS:
                    for tag in ['v5', *ARMS[ds]]:
                        base = ref if tag == 'v5' else [float(controls[(*i, tag)][k]) for i in ids]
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
    parser.add_argument('--directory', type=Path, default=ROOT/'results/v6')
    parser.add_argument('--summary-only', action='store_true')
    parser.add_argument('--refits', action='store_true', help='Also audit 80% deployment refits')
    args = parser.parse_args()
    if args.refits and args.summary_only:
        parser.error('--refits requires raw prediction records')
    if not args.summary_only:
        collect(args.directory)
    summarize(args.directory)
    if args.refits:
        prev.refits(args.directory, BLOCKS)
