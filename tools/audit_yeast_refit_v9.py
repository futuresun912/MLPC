"""Audit the separate Yeast deployment experiment from run_yeast_refit_v9.

Use --directory rerun/v9/yeast after fitting, or --summary-only to reproduce
the comparison from the public V8 and V9 strict fits and ten deployment rows.
"""
import argparse
from itertools import product
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy import io

if __package__:
    from . import audit_holdout_v8 as benchmark, audit_v4 as a, audit_v6 as v6
else:
    import audit_holdout_v8 as benchmark
    import audit_v4 as a
    import audit_v6 as v6

BLOCKS = ('v8', 'v9')
SPLITS = benchmark.SPLITS


def collect(folder, strict, permutations):
    labels = io.loadmat(a.ROOT/'data/yeast.mat', variable_names=['Y'])['Y'].astype(bool)
    rows = []
    for block, j in product(BLOCKS, SPLITS):
        path = folder/'predictions'/f'yeast_{block}_{j}.mat'
        fit, _, _ = v6.audit_one(path, 'yeast', block, j, labels, permutations[block][j-1])
        for k in (*a.KEYS, *'ABC'):
            a.close(fit[k], float(strict[block, j][k]), f'{path.name} strict {k}')
        z = io.loadmat(path, variable_names=['I', 'J', 'T', 'rule', 'recipe'], simplify_cells=True)
        r = io.loadmat(path.with_name('refit_'+path.name), simplify_cells=True)
        a.check(np.array_equal(r['D'], np.r_[z['I'], z['J']]) and
                np.array_equal(r['T'], z['T']), 'changed development or test partition')
        a.check(r['recipe'] == z['recipe'] and r['rule'].keys() == z['rule'].keys() and
                all(np.array_equal(r['rule'][k], v) for k, v in z['rule'].items()),
                'deployment changed recipe or calibration')
        test = labels[z['T'].astype(int)-1]
        scores = a.evaluate(test, r['S'], z['rule'])
        a.check(np.array_equal(a.decide(r['S'], z['rule']), r['H']), 'refit decisions')
        occ, widths = r['occ'], r['widths']
        a.check(len(occ) == len(widths) == 3 and len(occ[0]) == labels.shape[1]
                and len(occ[1]) == len(r['D'])+1 and widths[2] == widths[0]*widths[1],
                'refit core dimensions')
        zeros = {}
        for k, o, w, floor in zip('ABC', occ, widths, (.75, 2/3, .75)):
            a.check(np.count_nonzero(o) and np.all((o >= 0) & (o <= w) & (o == np.floor(o))),
                    'refit occupancy')
            zeros[k] = 1-o.sum()/(np.count_nonzero(o)*w)
            a.check(zeros[k] >= floor-a.EPS, 'refit sparsity '+k)
        rows.append(dict(dataset='yeast', block=block, split=j, recipe=r['recipe'],
                         **a.five(scores), **zeros))
    a.save(folder/'yeast_refits.csv', rows)


def audit(folder, summary_only):
    strict = {}
    permutations = {b: benchmark.check_splits('yeast', b) for b in BLOCKS}
    for b in BLOCKS:
        rows = benchmark.index(a.ROOT/'results'/b/'fits.csv', a.DATA, [b], [None])
        for j in SPLITS:
            strict[b, j] = rows['yeast', b, j, None]
    if not summary_only:
        collect(folder, strict, permutations)
    refits = benchmark.index(folder/'yeast_refits.csv', ['yeast'], BLOCKS, [None])
    paper, = [r for r in a.load(a.ROOT/'protocol/table_iii.csv') if r['dataset'] == 'yeast']
    summary = []
    for label in (*BLOCKS, 'all10'):
        pairs = list(product(BLOCKS if label == 'all10' else [label], SPLITS))
        for k in a.KEYS:
            target = float(paper['auc' if k == 'auc_label' else k])
            x = [float(strict[b, j][k]) for b, j in pairs]
            y = [float(refits['yeast', b, j, None][k]) for b, j in pairs]
            diff = [v-u for u, v in zip(x, y)]
            summary.append(dict(block=label, metric=k, splits=len(x), paper=target,
                                strict_mean=mean(x), refit_mean=mean(y), delta=mean(diff),
                                strict_sd=stdev(x), refit_sd=stdev(y), delta_sd=stdev(diff),
                                refit_wins=sum(d > a.EPS for d in diff),
                                ties=sum(abs(d) <= a.EPS for d in diff),
                                strict_splits_passed=sum(v >= target for v in x),
                                refit_splits_passed=sum(v >= target for v in y)))
            print(label, k, f'{mean(x):.6f} -> {mean(y):.6f} ({mean(diff):+.6f})')
    a.save(folder/'yeast_summary.csv', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=a.ROOT/'results/v9')
    parser.add_argument('--summary-only', action='store_true')
    args = parser.parse_args()
    audit(args.directory, args.summary_only)
