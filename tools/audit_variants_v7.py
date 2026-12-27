"""Check the Table IV predictions and the 15 exact overlaps with Table III."""
import argparse
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy import io

if __package__:
    from . import audit_v4 as a, audit_v5 as common
else:
    import audit_v4 as a
    import audit_v5 as common

ROOT = a.ROOT
DATA = ('birds', 'emotions', 'genbase')
VARIANTS = ('p22', 'p21', 'p12', 'p11')


def collect(folder):
    rows = []
    for ds in DATA:
        y = io.loadmat(ROOT/'data'/f'{ds}.mat', variable_names=['Y'])['Y'].astype(bool)
        indices = np.loadtxt(ROOT/'protocol/v7'/f'{ds}.csv', delimiter=',', dtype=int).T-1
        for j, perm in enumerate(indices, 1):
            a.check(np.array_equal(perm, np.random.default_rng(103000+j).permutation(len(y))), 'seed')
            for tag in VARIANTS:
                path = folder/'variants'/f'{ds}_{tag}_{j}.mat'
                z = io.loadmat(path, simplify_cells=True)
                *_, scores, zero = common.check_record(z, path, y, perm)
                a.check(np.array_equal(z['pq'], [int(t) for t in tag[1:]]), 'penalty')
                obj = np.atleast_1d(z['localObjective'])
                a.check(np.isfinite(obj).all() and np.all(np.diff(obj) <= 1e-9), 'local objective')
                if tag == 'p22':
                    main = io.loadmat(folder/'predictions'/f'{ds}_v7_{j}.mat', simplify_cells=True)
                    a.close(z['S'], main['S'], 'Table III score overlap')
                    a.check(np.array_equal(z['H'], main['H']), 'Table III decision overlap')
                rows.append(dict(dataset=ds, variant=tag, split=j, **a.five(scores), **dict(zip('ABC', zero))))
    a.save(folder/'variant_fits.csv', rows)


def summarize(folder):
    main = common.indexed(folder/'fits.csv')
    fits = a.load(folder/'variant_fits.csv')
    by_id = {(r['dataset'], r['variant'], int(r['split'])): r for r in fits}
    refs = {(r['dataset'], r['variant']): r for r in a.load(ROOT/'protocol/table_iv.csv')}
    a.check(len(fits) == len(by_id) == 60, 'missing or duplicate fit')
    rows = []
    for ds in DATA:
        for tag in VARIANTS:
            ref = refs[ds, tag]
            runs = [by_id[ds, tag, j] for j in range(1, 6)]
            for run in runs:
                a.check(all(float(run[k]) >= b-a.EPS for k, b in zip('ABC', [.75, 2/3, .75])), 'budget')
            for k in a.KEYS:
                paper = float(ref['auc' if k == 'auc_label' else k])
                x = [float(r[k]) for r in runs]
                if tag == 'p22':
                    a.close(x, [float(main[ds, 'v7', j][k]) for j in range(1, 6)], 'Table III overlap')
                rows.append(dict(dataset=ds, variant=tag, metric=k, paper=paper, mean=mean(x),
                                 sd=stdev(x), delta=mean(x)-paper, passed=int(mean(x) >= paper),
                                 splits_passed=sum(v >= paper for v in x)))
    a.save(folder/'variants.csv', rows)
    for auc in ('auc', 'auc_label'):
        sub = [r for r in rows if r['metric'] in ('acc', auc, 'macro', 'micro')]
        print(auc, sum(r['passed'] for r in sub), '/48',
              [(r['dataset'], r['variant'], r['metric'], round(r['mean'], 5)) for r in sub if not r['passed']])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', type=Path, default=ROOT/'results/v7')
    parser.add_argument('--summary-only', action='store_true')
    args = parser.parse_args()
    if not args.summary_only:
        collect(args.directory)
    summarize(args.directory)
