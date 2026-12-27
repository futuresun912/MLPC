"""Evaluate a five-split block of the frozen V7 estimators and pool with earlier blocks.

Generate the 30 main and 60 variant MAT files with run_v7 and run_variants_v7
on block 'v8' (default), 'v9', 'v10' or 'v11' (--block v10). Historical records come from the
public per-fit CSVs. Pooled results include all preceding blocks.
Use --summary-only to recompute both tables without datasets or MAT files.
"""
import argparse
from itertools import product
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy import io

if __package__:
    from . import audit_v7 as old, audit_variants_v7 as iv
    from . import audit_v4 as a, audit_v5 as common, audit_v6 as prev
else:
    import audit_v7 as old
    import audit_variants_v7 as iv
    import audit_v4 as a
    import audit_v5 as common
    import audit_v6 as prev

ROOT = a.ROOT
HISTORY = ROOT/'results/v7'
SEEDS = {'v8': 117000, 'v9': 136000, 'v10': 153000, 'v11': 170000}
SPLITS = range(1, 6)
RECIPES = dict(birds='local4', emotions='local4', genbase='rank',
               medical='tail7', rcv1s2='sparse', yeast='yeast6')


def holdouts(latest):
    """Ordered holdout blocks up to and including the requested one."""
    blocks = tuple(SEEDS)
    return blocks[:blocks.index(latest)+1]


def check_splits(ds, latest='v8'):
    """Check distinct test sets. They may still share individual observations."""
    tests = set()
    n = None
    fresh = None
    blocks = (*old.BLOCKS, *holdouts(latest))
    for block in blocks:
        folder = ROOT/'protocol'/('' if block == 'main' else block)
        p = np.loadtxt(folder/f'{ds}.csv', delimiter=',', dtype=int).T-1
        if n is None:
            n = p.shape[1]
        a.check(p.shape == (5, n) and np.all(np.sort(p, axis=1) == np.arange(n)),
                f'{ds} {block} permutations')
        if block == latest:
            fresh = p
        for j, perm in enumerate(p, 1):
            if block in SEEDS:
                expected = np.random.default_rng(SEEDS[block]+j).permutation(n)
                a.check(np.array_equal(perm, expected), f'{ds} {block} seed {j}')
            tests.add(tuple(sorted(perm[round(.8*n):])))
    a.check(len(tests) == len(blocks)*len(SPLITS), f'{ds} duplicate test sets')
    return fresh


def collect(folder, splits, latest='v8'):
    main, variants = [], []
    overlap = []
    for ds in a.DATA:
        data = io.loadmat(ROOT/'data'/f'{ds}.mat', variable_names=['X', 'Y'])
        x, y = data['X'], data['Y'].astype(bool)
        a.check(len(y) == x.shape[0] == splits[ds].shape[1], 'dataset size')
        groups = a.feature_groups(x) if ds == 'genbase' and latest in ('v9','v10','v11') else None
        for j, perm in enumerate(splits[ds], 1):
            path = folder/'predictions'/f'{ds}_{latest}_{j}.mat'
            z = io.loadmat(path, simplify_cells=True)
            train, val, _, scores, zero = common.check_record(z, path, y, perm)
            a.check(z['recipe'] == RECIPES[ds], 'incorrect prediction recipe')
            if ds == 'medical':
                e = z['extra']
                a.check(np.array_equal(e['count'], train.sum(axis=0)), 'training counts')
                for key, src, dst in [('J', e['previousValidation'], e['validation']),
                                      ('T', e['previous'], z['S'])]:
                    old.check_cold(x[z['I'].astype(int)-1], train, x[z[key].astype(int)-1], src, dst)
                a.close(prev.calibration(train, val, e['validation'], z['rule']),
                        z['quality'], 'medical calibration')
            elif ds == 'yeast':
                prev.audit_one(path, ds, latest, j, y, perm)
            if groups is not None:
                overlap.append(a.check_overlap(path, ds, latest, j, groups, y))
            key = dict(dataset=ds, block=latest, split=j)
            main.append(dict(**key, recipe=z['recipe'], **a.five(scores), **dict(zip('ABC', zero)),
                             validation=z['quality'], fit_cpu_s=z['fitTime'], predict_cpu_s=z['predictTime']))
            if ds not in iv.DATA:
                continue
            for tag in iv.VARIANTS:
                p = folder/'variants'/f'{ds}_{latest}_{tag}_{j}.mat'
                u = io.loadmat(p, simplify_cells=True)
                *_, metrics, within = common.check_record(u, p, y, perm)
                a.check(np.array_equal(u['pq'], [int(t) for t in tag[1:]]), 'wrong penalty pair')
                obj = np.atleast_1d(u['localObjective'])
                a.check(np.isfinite(obj).all() and np.all(np.diff(obj) <= 1e-9), 'local objective')
                if tag == 'p22':
                    # For local4 the main record preserves the local subproblem history.
                    field = 'localObjective' if z['recipe'] == 'local4' else 'objective'
                    a.close(z['objective'], u[field], 'Table III and IV objective')
                    a.close(z['S'], u['S'], 'Table III and IV scores')
                    a.check(np.array_equal(z['H'], u['H']), 'Table III and IV decisions')
                variants.append(dict(**key, variant=tag, **a.five(metrics), **dict(zip('ABC', within))))
    if overlap:
        print('Genbase test rows with a training match', sum(r['seen'] for r in overlap),
              'of', sum(r['test'] for r in overlap),
              'unmatched split means', {k: mean(r[k] for r in overlap) for k in a.KEYS})
    a.save(folder/'fits.csv', main)
    a.save(folder/'variant_fits.csv', variants)


def index(path, datasets, blocks, tags):
    rows = a.load(path)
    keys = {(r['dataset'], r.get('block', 'v7'), int(r['split']), r.get('variant')): r for r in rows}
    a.check(len(rows) == len(keys) and set(keys) == set(product(datasets, blocks, SPLITS, tags)),
            f'{path} duplicate or missing fit')
    for (ds, _, _, tag), row in keys.items():
        if tag is None:
            a.check(row['recipe'] == RECIPES[ds], 'recipe mismatch')
        a.check(all(0 <= float(row[m]) <= 1 for m in a.KEYS), 'metric range')
        a.check(all(floor-a.EPS <= float(row[k]) <= 1 for k, floor in zip('ABC', [.75, 2/3, .75])),
                'core budgets')
    return keys


def summarize(folder, table, datasets, history, tags, filename, output, latest='v8'):
    fits = index(HISTORY/filename, datasets, history, tags)
    for block in holdouts(latest):
        source = folder if block == latest else ROOT/'results'/block
        fits.update(index(source/filename, datasets, [block], tags))
    refs = {(r['dataset'], r.get('variant')): r for r in a.load(ROOT/'protocol'/f'table_{table}.csv')}
    a.check(set(refs) == set(product(datasets, tags)), 'published reference rows')
    summary = []
    for blocks in [(latest,), (*history, *holdouts(latest))]:
        label = latest if len(blocks) == 1 else f'all{len(SPLITS)*len(blocks)}'
        for ds, tag in product(datasets, tags):
            runs = [fits[ds, b, j, tag] for b, j in product(blocks, SPLITS)]
            key = dict(block=label, dataset=ds)
            if tag is not None:
                key['variant'] = tag
            for k in a.KEYS:
                paper = float(refs[ds, tag]['auc' if k == 'auc_label' else k])
                x = [float(r[k]) for r in runs]
                summary.append(dict(**key, metric=k, splits=len(x), paper=paper, mean=mean(x),
                                    sd=stdev(x), delta_paper=mean(x)-paper, passed=int(mean(x) >= paper),
                                    splits_passed=sum(t >= paper for t in x)))
        for auc in ('auc', 'auc_label'):
            sub = [r for r in summary if r['block'] == label and r['metric'] in ('acc', auc, 'macro', 'micro')]
            misses = [(r['dataset'], r.get('variant', ''), r['metric'], r['mean']) for r in sub if not r['passed']]
            print(table.upper(), label, auc, f"{len(sub)-len(misses)}/{len(sub)} means",
                  f"{sum(r['splits_passed'] for r in sub)}/{sum(r['splits'] for r in sub)} splits", misses)
            if table == 'iv':
                winners = {tag: 0 for tag in tags}
                for ds, metric in product(datasets, ['acc', auc, 'macro', 'micro']):
                    group = {r['variant']: r['mean'] for r in sub
                             if (r['dataset'], r['metric']) == (ds, metric)}
                    first, second = sorted(group, key=group.get, reverse=True)[:2]
                    if group[first] > group[second]+a.EPS:
                        winners[first] += 1
                print('Strict Table IV leaders', winners)
    a.save(folder/output, summary)
    return fits


def audit(folder, summary_only, latest='v8'):
    splits = {ds: check_splits(ds, latest) for ds in a.DATA}
    if not summary_only:
        collect(folder, splits, latest)
    main = summarize(folder, 'iii', a.DATA, old.BLOCKS, [None], 'fits.csv', 'summary.csv', latest)
    variants = summarize(folder, 'iv', iv.DATA, ['v7'], iv.VARIANTS, 'variant_fits.csv', 'variants.csv', latest)
    for ds, block, j in product(iv.DATA, ('v7', *holdouts(latest)), SPLITS):
        row, other = main[ds, block, j, None], variants[ds, block, j, 'p22']
        for k in (*a.KEYS, *'ABC'):
            a.close(float(row[k]), float(other[k]), f'{ds} {block} {j} Table III and IV {k}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--block', choices=SEEDS, default='v8')
    parser.add_argument('--directory', type=Path, help='default: results/<block>')
    parser.add_argument('--summary-only', action='store_true')
    args = parser.parse_args()
    audit(args.directory or ROOT/'results'/args.block, args.summary_only, args.block)
