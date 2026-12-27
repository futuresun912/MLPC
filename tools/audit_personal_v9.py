"""Recompute V9 contrast gains, decisions and paired comparisons.

Use --summary-only for the public CSVs. The raw check also verifies both
validation losses, the training-dependent thresholds, Gram dispersion and
the V8 overlap. Cached scores cannot independently verify training itself.
"""
import argparse
from pathlib import Path
from statistics import mean, stdev
import numpy as np
from scipy import io, sparse
if __package__:
    from . import audit_v4 as a
else:
    import audit_v4 as a

MODES = ('joint', 'global', 'local')
ARMS = MODES + tuple('v8_'+k for k in MODES) + ('drop', 'pool')
BLOCKS = ('v8', 'v9')
KEYS = (*a.KEYS, 'mse')


def rule(row, y):
    prior = y.mean(0) + .01
    base, alpha = map(float, (row['base'], row['alpha']))
    a.check(alpha in (0, .2, .4) and .05 <= base <= .65, 'invalid calibration')
    return dict(threshold=base*(prior/prior.mean())**alpha, atleastone=y.any(axis=1).all())


def verify(file, train, val, test, rows, mode):
    d = io.loadmat(file, simplify_cells=True)
    u, l, pool = d['U'], d['L'], d['pool']
    pool[d['near'] <= 0] = 0
    a.check(u.shape == (len(val)+len(test), val.shape[1]), 'shape')
    a.check(np.all(d['spread'] >= 0) and np.isfinite(d['spread']).all(), 'dispersion')
    a.check(np.all(l[d['near'] <= 0] == 0), 'nonzero isolated prediction')
    a.check(np.all(np.diff(d['h']['objective']) <= 1e-7), 'objective')
    if mode == 'global':
        a.check(not np.count_nonzero(l) and not np.count_nonzero(d['B']), 'global path')
    if mode == 'local':
        a.check(not np.count_nonzero(u) and not np.count_nonzero(d['b0']), 'local path')
    n = len(val)
    delta = (l-pool)[:n]
    residual = val-u[:n]-pool[:n]
    energy = np.sum(delta**2)
    g = 1.
    if energy > np.finfo(float).eps*max(1., np.sum(residual**2)):
        g = np.clip((np.sum(delta*residual)+.1*energy)/(1.1*energy), 0., 1.5)
    logged = float(rows[0]['fit_gain'])
    a.close(logged, g, 'gain')
    # Reuse the recorded double for score ties after checking it independently.
    old = u+l
    new = old if logged == 1 else u+(pool+logged*(l-pool))
    a.close([float(rows[0][k]) for k in ('fit_before','fit_after')],
            [np.mean((val-x[:n])**2) for x in (old, new)], 'validation MSE')
    a.close([float(rows[0][k]) for k in 'ABC'], d['within'], 'sparsity')
    metrics = a.evaluate(val, new[:n], rule(rows[0], train))
    a.close(float(rows[0]['fit_quality']), mean(metrics[k] for k in a.KEYS[:4]), 'validation')
    reference = a.decide(new[n:], rule(rows[0], train))
    a.close(d['old']['threshold'], rule(rows[1], train)['threshold'], 'V8 rule')
    scores = {mode:new, 'v8_'+mode:old, 'drop':u, 'pool':u+pool}
    for row in rows:
        s = scores[row['arm']][n:]
        h = a.decide(s, rule(row, train))
        m = a.metrics(test, s, h)
        m['mse'] = np.mean((test-s)**2)
        a.close([float(row[k]) for k in KEYS], [m[k] for k in KEYS], row['arm'])
        a.check(int(row['changed']) == (reference != h).any(axis=1).sum(), 'changed rows')


def collect(raw, datasets=a.DATA, blocks=BLOCKS):
    result = []
    for ds in datasets:
        y = io.loadmat(a.ROOT/'data'/f'{ds}.mat', variable_names=['Y'])['Y']
        y = np.asarray(y.toarray() if sparse.issparse(y) else y, dtype=bool)
        cuts = [round(len(y)*q) for q in (.6,.8)]
        for b in blocks:
            idx = np.loadtxt(a.ROOT/'protocol'/b/f'{ds}.csv', delimiter=',', dtype=int)-1
            for j, order in enumerate(idx.T, 1):
                a.check(np.array_equal(np.sort(order), np.arange(len(y))), 'permutation')
                train, val, test = np.split(y[order], cuts)
                for mode in MODES:
                    file = raw/f'{ds}_{b}_{j}_{mode}.mat'
                    rows = a.load(file.with_suffix('.csv'))
                    a.check([r['arm'] for r in rows] == [mode,'v8_'+mode]+
                            (['drop','pool'] if mode=='joint' else []), 'arms')
                    a.check(all((r['dataset'],r['block'],int(r['split'])) == (ds,b,j)
                                for r in rows), 'identity')
                    verify(file, train, val, test, rows, mode)
                    result.extend(rows)
    return result


def summarize(rows, datasets=a.DATA, blocks=BLOCKS):
    history = {(r['dataset'], int(r['split']), r['arm']):r
               for r in a.load(a.ROOT/'results/v8/personal.csv')
               if r['block']=='v8' and r['arm'] in MODES}
    ix = {(r['dataset'], r['block'], int(r['split']), r['arm']):r for r in rows}
    a.check(len(ix) == len(rows) == len(datasets)*len(blocks)*5*len(ARMS), 'coverage')
    out = []
    for ds in datasets:
        for b in blocks:
            for j in range(1,6):
                for arm in ARMS:
                    r = ix[ds,b,j,arm]
                    a.check(all(0 <= float(r[k]) <= 1 for k in a.KEYS), 'out of range')
                    a.check(0 <= float(r['fit_gain']) <= 1.5 and
                            float(r['fit_after']) <= float(r['fit_before'])+a.EPS, 'gain')
                    a.check(all(float(r[k]) >= v-a.EPS for k,v in zip('ABC',(.75,2/3,.75))), 'budget')
                    if arm in ('drop','pool'):
                        a.check(all(r[k] == ix[ds,b,j,'joint'][k] for k in ('base','alpha')), 'frozen')
                    if b == 'v8' and arm.startswith('v8_'):
                        old = history[ds,j,arm[3:]]
                        a.close([float(r[k]) for k in a.KEYS], [float(old[k]) for k in a.KEYS],
                                f'{ds} {j} {arm} historical comparison')
                for k in KEYS:
                    a.close(float(ix[ds,b,j,'global'][k]),float(ix[ds,b,j,'v8_global'][k]),'global')
    for label, group in [(b,[b]) for b in blocks]+[('all10',blocks)]:
        for ds in datasets:
            for k in KEYS:
                def vals(arm):
                    return [float(ix[ds,b,j,arm][k]) for b in group for j in range(1,6)]
                x = vals('joint')
                for arm in ('global','local','v8_joint','drop','pool'):
                    y = vals(arm)
                    sign = -1 if k == 'mse' else 1
                    d = [sign*(i-j) for i,j in zip(x,y)]
                    out.append(dict(block=label,dataset=ds,metric=k,control=arm,splits=len(x),
                                    joint_mean=mean(x),control_mean=mean(y),benefit=mean(d),
                                    paired_sd=stdev(d),wins=sum(i>a.EPS for i in d),
                                    ties=sum(abs(i)<=a.EPS for i in d),losses=sum(i< -a.EPS for i in d)))
        for auc in ('auc','auc_label'):
            cells = [r for r in out if r['block']==label and r['metric'] in ('acc',auc,'macro','micro')]
            wins = {k: {(r['dataset'],r['metric']) for r in cells if r['control']==k and
                        r['benefit']>a.EPS} for k in ('global','local','v8_joint','drop','pool')}
            print(label,auc,{k:len(v) for k,v in wins.items()},'both',len(wins['global'] & wins['local']))
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,default=a.ROOT/'results/v9')
    p.add_argument('--summary-only',action='store_true')
    args = p.parse_args()
    folder = args.directory
    fits = folder/'personal.csv'
    records = a.load(fits) if args.summary_only else collect(folder/'personal')
    summary = summarize(records)
    if not args.summary_only:
        a.save(fits,records)
    a.save(folder/'personal_summary.csv',summary)
