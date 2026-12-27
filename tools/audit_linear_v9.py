"""Replay linear V9 scores and support statistics from run_linear_v9 records.

Use --directory rerun/v9 after MATLAB. Use --summary-only on results/v9
for the checked-in CSVs. This checks the reported scores and support counts,
not a refit of the cores or the optimality of the validation threshold.
"""
import argparse
from itertools import product
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy import io, sparse

if __package__:
    from . import audit_v4 as a, audit_v5 as common, audit_holdout_v8 as holdout
else:
    import audit_v4 as a
    import audit_v5 as common
    import audit_holdout_v8 as holdout


BLOCKS = ('v9', 'v8')
KEYS = a.KEYS
BUDGET = np.array([.75, 2/3, .75])


def screen(x, y):
    """Reproduce the screen using only training inputs and training labels."""
    if sparse.issparse(x) and x.shape[1] > 10000:
        assoc = (x.T @ y.astype(float)) / np.sqrt(1 + y.sum(axis=0))
        return np.sort(np.argsort(-assoc.max(axis=1), kind='stable')[:1536]) + 1
    return np.unique(x.nonzero()[1]) + 1


def replay(folder, name, block, j, x, y, perm):
    path = folder/'linear'/f'{name}_{block}_{j}.mat'
    z = io.loadmat(path, simplify_cells=True)
    train, _, _, scores, within = common.check_record(z, path, y, perm)
    fit, test = perm[:len(train)], perm[round(len(y)*.8):]
    a.check(np.array_equal(z['keep'], screen(x[fit], train)), 'training feature screen')
    a.check(len(z['occ'][2]) == len(z['keep'])+1, 'bias or feature count')
    o = z['opt']
    a.check(o['p'] == o['q'] == 2 and o['mode'] == 'joint' and
            o['init'] == 'ridge' and o['penalty'] == 'exclusive' and
            o['seed'] == 16+j and o['r1'] == y.shape[1], 'original solver settings')
    a.close(z['widths'][:2], [o['r1'], o['r2']], 'ranks')
    if name == 'rcv1s2':
        config, pairs = (4, 3, .25), [(1, 1)]
    elif sparse.issparse(x):
        config, pairs = (6, 7, .25), [(.5, .5), (.8, .8)]
    else:
        config, pairs = (10, 35, 2.5), [(1.5, 1.5), (.1, 6), (.05, 10), (.3, 4)]
        if y.shape[1] <= 8:
            pairs = pairs[1:] + pairs[:1]
    a.close([o['r2'], o['max_iter'], o['warm_lambda']], config, 'solver budget')
    log = np.atleast_2d(z['search'])
    a.check(log.shape[1] == 7 and np.isfinite(log).all(), 'support search')
    a.check(len(log) <= len(pairs), 'support search length')
    a.close(log[:, :2], pairs[:len(log)], 'penalty sequence')
    a.close(log[:, 6], (BUDGET-log[:, 3:6]).clip(min=0).sum(axis=1), 'support deficit')
    idx = int(z['index'])-1
    a.check(idx == log[:, 6].argmin() and np.all(log[:-1, 6] > 1e-12), 'support selection')
    steps = len(z['objective'])-1
    a.close(log[idx, :6], [o['lambda1'], o['lambda2'], steps, *within], 'selected fit')
    a.check(0 < steps <= o['max_iter'], 'iteration cap')
    a.close(z['S'], z['common'] + z['local'], 'joint score decomposition')
    # Keep all weights and the decision rule fixed. This is not a trained
    # global-only ablation. The scores support a direct dependence check.
    shared = a.evaluate(y[test], z['common'], z['rule'])
    relative = np.linalg.norm(z['local']) / max(1e-15, np.linalg.norm(z['S']))
    empty = {f'empty_{k}': float(np.mean(occ == 0)) for k, occ in zip('ABC', z['occ'])}
    return dict(dataset=name, block=block, split=j, **a.five(scores),
                **dict(zip('ABC', within)), **empty, validation=z['quality'],
                r1=int(o['r1']), r2=int(o['r2']), features=len(z['keep']),
                lambda1=o['lambda1'], lambda2=o['lambda2'], attempts=len(log), steps=steps,
                initial=z['objective'][0], final=z['objective'][-1],
                fit_cpu_s=z['fitTime'], predict_cpu_s=z['predictTime'],
                local_ratio=relative, **{f'common_{k}': float(shared[k]) for k in KEYS})


def collect(folder, blocks):
    rows = []
    for name in a.DATA:
        data = io.loadmat(a.ROOT/'data'/f'{name}.mat', variable_names=['X', 'Y'])
        x, y = data['X'], data['Y'].astype(bool)
        if sparse.issparse(x):
            x = x.tocsr()
        for block in blocks:
            for j, perm in enumerate(holdout.check_splits(name, block), 1):
                rows.append(replay(folder, name, block, j, x, y, perm))
    a.save(folder/'linear_fits.csv', rows)


def summarize(folder, blocks):
    rows = a.load(folder/'linear_fits.csv')
    idx = {(r['dataset'], r['block'], int(r['split'])): r for r in rows}
    a.check(len(rows) == len(idx) and set(idx) == set(product(a.DATA, blocks, range(1, 6))),
            'missing or duplicate linear fit')
    thresholds = {r['dataset']: r for r in a.load(a.ROOT/'protocol/table_iii.csv')}
    out = []
    for block in blocks:
        for name in a.DATA:
            group = [idx[name, block, j] for j in range(1, 6)]
            item = dict(dataset=name, block=block, n=len(group))
            for k in (*KEYS, *'ABC', 'empty_A', 'empty_B', 'empty_C', 'validation',
                      'local_ratio', 'fit_cpu_s', 'predict_cpu_s'):
                values = [float(r[k]) for r in group]
                a.check(all(np.isfinite(v) and v >= 0 for v in values), f'invalid {k}')
                item[k] = mean(values)
                if k in KEYS:
                    base = float(thresholds[name]['auc' if k == 'auc_label' else k])
                    common_mean = mean(float(r['common_'+k]) for r in group)
                    a.check(max(values) <= 1 and 0 <= common_mean <= 1, 'metric range')
                    item[k+'_sd'] = stdev(values)
                    item[k+'_pass'] = int(item[k] >= base)
                    item[k+'_splits_passed'] = sum(v >= base for v in values)
                    item[k+'_minus_common'] = item[k]-common_mean
                elif k in ('A', 'B', 'C'):
                    item[k+'_min'] = min(values)
                    a.check(max(values) <= 1 and min(values) >= BUDGET['ABC'.index(k)]-a.EPS,
                            'within-active support budget')
            out.append(item)
        for auc in ('auc', 'auc_label'):
            count = sum(r[k+'_pass'] for r in out if r['block'] == block
                        for k in ('acc', auc, 'macro', 'micro'))
            print(f'{block} {auc}: {count}/24 linear means at or above Table III')
    a.save(folder/'linear_summary.csv', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=a.ROOT/'results/v9')
    parser.add_argument('--summary-only', action='store_true')
    parser.add_argument('--block', choices=(*BLOCKS,'v10','v11'), help='audit one complete block in isolation')
    args = parser.parse_args()
    blocks = (args.block,) if args.block else BLOCKS
    if not args.summary_only:
        collect(args.directory, blocks)
    summarize(args.directory, blocks)
