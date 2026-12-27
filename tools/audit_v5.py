"""Recompute V5 split metrics, validation choices, supports and paired controls.

Use --summary-only on the public CSVs, or supply the output directory of run_v5.
The paper table is accessed during summarization, never during fitting.
"""
import argparse
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy import io

if __package__:
    from . import audit_v4 as a
else:
    import audit_v4 as a

BLOCKS = (*a.BLOCKS, 'v5')
CHANGED = ('medical', 'yeast')
ROOT = a.ROOT
KEYS = a.KEYS


def audit_one(path, ds, block, j, y, perm):
    z = io.loadmat(path, simplify_cells=True)
    train, val, test, metrics, within = check_record(z, path, y, perm)
    s, rule = z['S'], z['rule']
    key = dict(dataset=ds, block=block, split=j)
    extras = z.get('extra', {})
    row = dict(**key, recipe=z['recipe'], **a.five(metrics), **dict(zip('ABC', within)),
               validation=z['quality'], fit_cpu_s=z['fitTime'], predict_cpu_s=z['predictTime'])
    previous = s
    ref = metrics
    ctrl = []
    if ds in CHANGED:
        before = extras['before']
        previous = before['S']
        ref = a.evaluate(test, previous, before['rule'])
        null = a.evaluate(test, extras['globalOnly'], rule)
        ctrl.append(dict(**key, **a.five(null)))
    if ds == 'medical':
        tail = extras['tail']
        vs = np.moveaxis(tail['validation'], 2, 0)
        a.check(vs.shape == (2, *val.shape), 'tail validation dimensions')
        q = [a.quality(a.evaluate(val, v, t)) for v, t in zip(vs, tail['rules'])]
        a.close(q, tail['quality'], 'tail validation')
        chosen = int(tail['quality'][1] > tail['quality'][0])
        a.check(z['recipe'] == ('tail4', 'tail5')[chosen], 'tail choice')
        a.close(max(q), z['quality'], 'selected validation')
        a.close(tail['rules'][chosen]['threshold'], rule['threshold'], 'validation rule')
        if not chosen:
            a.close(previous, s, 'V4 fallback')
        cold = ~train.any(axis=0)
        if cold.any():
            a.check(np.all(np.ptp(s[:, cold], axis=1) == 0), 'distinct unseen label scores')
    row.update({'v4_'+k: float(ref[k]) for k in KEYS})
    cover = []
    if ds in ('medical', 'genbase', 'yeast'):
        counts = train.sum(axis=0)
        now, valid = a.auc_by_row(test.T, s.T)
        old, _ = a.auc_by_row(test.T, previous.T)
        for tag, active in [('0', counts == 0), ('1-4', (counts > 0) & (counts < 5)),
                            ('5+', counts >= 5)]:
            ok = active & valid
            cover.append(dict(**key, positives=tag, valid_labels=ok.sum(), total_valid=valid.sum(),
                              v4_sum=old[ok].sum(), v5_sum=now[ok].sum(),
                              v5_auc_error=(1-now[ok]).sum()/valid.sum()))
    return row, ctrl, cover


def check_record(z, path, y, perm):
    """Check the prediction schema shared by the V5 and V6 experiments."""
    indices = np.split(perm, [round(len(y)*.6), round(len(y)*.8)])
    for k, idx in zip('IJT', indices):
        a.check(np.array_equal(z[k], idx+1), f'{path.name} {k} mismatch')
    train, val, test = [y[idx] for idx in indices]
    s, rule = z['S'], z['rule']
    f = train.mean(axis=0)+.01
    a.check(bool(rule['atleastone']) == train.any(axis=1).all(), 'empty-row rule')
    a.close(rule['threshold'], rule['base']*(f/f.mean())**rule['alpha'], 'threshold')
    a.check(np.array_equal(a.decide(s, rule), z['H']), 'decisions')
    metrics = a.evaluate(test, s, rule)
    for k, value in metrics.items():
        a.close(value, z['scores'][k], k)
    obj = np.atleast_1d(z['objective'])
    a.check(len(obj) and np.isfinite(obj).all() and
            np.all(np.diff(obj) <= a.EPS*max(1, obj[0])), 'objective')
    occ, widths = z['occ'], z['widths']
    a.check(len(occ) == len(widths) == 3 and len(occ[0]) == train.shape[1]
            and len(occ[1]) == len(train)+1 and widths[2] == widths[0]*widths[1],
            'core dimensions')
    within = []
    for o, w in zip(occ, widths):
        a.check(w > 0 and len(o) > 0 and np.count_nonzero(o) > 0 and
                np.all((0 <= o) & (o <= w) & (o == np.floor(o))), 'invalid support')
        within.append(1-o.sum()/(np.count_nonzero(o)*w))
    a.close(within, z['within'], 'zeros in nonempty rows')
    a.check(np.all(np.array(within) >= np.array([.75, 2/3, .75])-a.EPS), 'zero budgets')
    return train, val, test, metrics, within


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
                if block == 'v5':
                    expected = np.random.default_rng(73000+j).permutation(len(labels))
                    a.check(np.array_equal(perm, expected), 'V5 seed mismatch')
                path = folder/'predictions'/f'{ds}_{block}_{j}.mat'
                fit, ctrl, cov = audit_one(path, ds, block, j, labels, perm)
                fits.append(fit)
                controls.extend(ctrl)
                coverage.extend(cov)
                overlap.append(a.check_overlap(path, ds, block, j, groups, labels))
        print('Audited', ds, flush=True)
    for key, rows in [('fits', fits), ('controls', controls), ('coverage', coverage), ('overlap', overlap)]:
        a.save(folder/(key+'.csv'), rows)


def refits(folder, blocks=BLOCKS):
    """Check deployment predictions separately from Table III."""
    rows = []
    for ds in CHANGED:
        labels = io.loadmat(ROOT/'data'/f'{ds}.mat', variable_names=['Y'])['Y'].astype(bool)
        for block in blocks:
            for j in range(1, 6):
                path = folder/'predictions'/f'{ds}_{block}_{j}.mat'
                z = io.loadmat(path, simplify_cells=True)
                r = io.loadmat(path.with_name('refit_'+path.name), simplify_cells=True)
                a.check(np.array_equal(r['D'], np.r_[z['I'], z['J']]) and
                        np.array_equal(r['T'], z['T']), 'refit rows')
                a.check(r['recipe'] == z['recipe'], 'deployment recipe')
                for k, v in z['rule'].items():
                    a.close(r['rule'][k], v, 'frozen calibration '+k)
                a.check(np.array_equal(a.decide(r['S'], z['rule']), r['H']), 'refit decisions')
                test = labels[z['T'].astype(int)-1]
                record = dict(dataset=ds, block=block, split=j, recipe=z['recipe'],
                              **a.five(a.evaluate(test, r['S'], z['rule'])))
                for key, idx in [('60', z['I']), ('80', r['D'])]:
                    cold = ~labels[idx.astype(int)-1].any(axis=0)
                    record['valid_unseen'+key] = int(sum(cold & test.any(axis=0) & ~test.all(axis=0)))
                for k, o, w, budget in zip('ABC', r['occ'], r['widths'], [.75, 2/3, .75]):
                    a.check(np.count_nonzero(o) and np.all((o >= 0) & (o <= w)), 'refit support')
                    record[k] = 1-o.sum()/(np.count_nonzero(o)*w)
                    a.check(record[k] >= budget-a.EPS, 'refit budget '+k)
                rows.append(record)
    a.save(folder/'development.csv', rows)
    print('Verified', len(rows), 'deployment refits separately.')


def indexed(path, name='dataset'):
    rows = a.load(path)
    result = {(r[name], r['block'], int(r['split'])): r for r in rows}
    a.check(len(result) == len(rows), 'duplicate run in '+path.name)
    return result


def summarize(folder):
    fits = indexed(folder/'fits.csv')
    controls = indexed(folder/'controls.csv')
    v4 = indexed(ROOT/'results/v4/fits.csv', 'job')
    refs = {r['dataset']: r for r in a.load(ROOT/'protocol/table_iii.csv')}
    a.check(len(fits) == 150 and len(controls) == 50, 'incomplete V5 fits')
    for key, r in fits.items():
        if key[1] in a.BLOCKS:
            a.close([float(r['v4_'+k]) for k in KEYS], [float(v4[key][k]) for k in KEYS],
                    f'V4 published control {key}')
        a.check(all(float(r[k]) >= m-a.EPS for k, m in zip('ABC', [.75, 2/3, .75])), 'support')
    scores, paired = [], []
    for block in (*BLOCKS, 'previous20', 'all25'):
        groups = BLOCKS if block == 'all25' else a.BLOCKS if block == 'previous20' else (block,)
        for ds in a.DATA:
            ids = [(ds, b, j) for b in groups for j in range(1, 6)]
            for k in KEYS:
                x = [float(fits[i][k]) for i in ids]
                ref = [float(fits[i]['v4_'+k]) for i in ids]
                paper = float(refs[ds]['auc' if k == 'auc_label' else k])
                header = dict(block=block, dataset=ds, metric=k)
                scores.append(dict(**header, splits=len(x), paper=paper, mean=mean(x), sd=stdev(x),
                                   v4=mean(ref), delta_v4=mean(x)-mean(ref), delta_paper=mean(x)-paper,
                                   passed=int(mean(x) >= paper), splits_passed=sum(v >= paper for v in x)))
                if ds in CHANGED:
                    for tag, base in [('v4', ref), ('no_local', [float(controls[i][k]) for i in ids])]:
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
    parser.add_argument('--directory', type=Path, default=ROOT/'results/v5')
    parser.add_argument('--summary-only', action='store_true')
    parser.add_argument('--refits', action='store_true', help='Also audit 80% deployment refits')
    args = parser.parse_args()
    if args.refits and args.summary_only:
        parser.error('--refits requires raw prediction records')
    if not args.summary_only:
        collect(args.directory)
    summarize(args.directory)
    if args.refits:
        refits(args.directory)
