"""Audit the V10 linear penalty study separately from extended Table IV.

Full mode replays validation utilities, scan choices, test decisions, support
counts and reported metrics. This tests the stored predictions, not the full
fit. --summary-only verifies the public search tables and regenerates means.
"""
import argparse
from itertools import product
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy import io, sparse

if __package__:
    from . import audit_v4 as a
else:
    import audit_v4 as a

DATA = ('birds', 'emotions', 'genbase')
BLOCKS = ('v10', 'v9')
ARMS = ('p22', 'p21', 'p12', 'p11', 'ridge')
PICKS = ('validation', 'screen', 'anchor')
GRID = (.001, .03, .3, 1.)
BUDGET = np.array([.75, 2/3, .75])
BASES = np.array([.05, .075, .10, .125, .15, .175, .20, .225, .25, .275,
                  .30, .325, .35, .375, .40, .425, .45, .475, .50, .55, .60, .65])


def utility(train, val, t):
    v, rule = t['validation'], t['rule']
    prior = train.mean(0)+.01
    prior = prior/prior.mean()
    force = train.any(axis=1).all()
    a.check(bool(rule['atleastone']) == force and rule['base'] in BASES and
            rule['alpha'] in (0., .2, .4), 'threshold settings')
    a.close(rule['threshold'], rule['base']*prior**rule['alpha'], 'thresholds')
    m = a.evaluate(val, v, rule)
    selected = m['acc']+m['micro']+m['macro']
    # Verify maximization over the 66 threshold choices. Compare utilities
    # with tolerance because exact argmax ties can depend on summation order.
    scale = prior**np.array([0., .2, .4])[:,None]
    grid = (BASES[:,None,None]*scale[None,...]).reshape(-1, v.shape[1])
    h = v[None,...] >= grid[:,None,:]
    if force:
        j, i = np.nonzero(~h.any(axis=2))
        h[j, i, v.argmax(1)[i]] = True
    pos = h & val
    acc = (pos.sum(2)/(h | val).sum(2).clip(min=1)).mean(1)
    den = h.sum(1)+val.sum(0)
    macro = (2*pos.sum(1)/den.clip(min=1)).mean(1)
    micro = 2*pos.sum((1,2))/den.sum(1).clip(min=1)
    a.close(selected, (acc+macro+micro).max(), 'validation optimum')
    a.close(t['quality'], (selected+m['auc'])/4, 'utility')


def choose(candidates):
    ids = range(len(candidates))
    best = max(ids, key=lambda i: float(candidates[i]['quality']))
    ok = [i for i in ids if int(candidates[i]['feasible'])]
    lean = max(ok, key=lambda i: float(candidates[i]['quality'])) if ok else best
    return [best+1, lean+1, len(candidates)]


def candidate(key, j, t, y, val, rows, widths):
    obj = np.atleast_1d(t['objective'])
    a.check(np.all(np.isfinite(obj)) and len(obj) == 1+t['steps'] and
            np.all(np.diff(obj) <= 1e-9*max(1., obj[0])), 'objective trajectory')
    utility(y, val, t)
    row = dict(**key, index=j, ratio=t['ratio'], weight=t['lambda'],
               initial_loss=t['initial_loss'], initial=obj[0], final=obj[-1], loss=t['loss'],
               steps=int(t['steps']), quality=t['quality'], feasible=t['feasible'])
    for k, name in enumerate('ABC'):
        occ, width = t['occ'][k], widths[k]
        a.check(occ.shape == (rows[k],) and np.all((0 <= occ) & (occ <= width)) and
                np.array_equal(occ, occ.astype(int)), 'row occupancies')
        active = np.count_nonzero(occ)
        zero = 1-occ.sum()/(active*width) if active else 0.
        a.close(t['empty'][k], len(occ)-active, 'empty groups')
        a.close(t['z'][k], zero, 'within-active zeros')
        row['start_'+name] = t['start_zero'][k]
        row['cost_'+name] = t['reference'][k]
        row['empty_'+name] = len(occ)-active
        row['zero_'+name] = float(zero)
    b = t['occ'][1]
    row['local_rows'] = len(b)-1
    row['active_local_rows'] = np.count_nonzero(b[:-1])
    row['active_global'] = int(b[-1] > 0)
    return row


def raw(folder, blocks):
    candidates, selected = [], []
    for ds in DATA:
        d = io.loadmat(a.ROOT/'data'/f'{ds}.mat', variable_names=['X','Y'])
        text = sparse.issparse(d['X'])
        y = d['Y']
        y = np.asarray(y.toarray() if sparse.issparse(y) else y, dtype=bool)
        cuts = [round(len(y)*q) for q in (.6,.8)]
        r, s = y.shape[1], 6 if text else 10
        for b in blocks:
            idx = np.loadtxt(a.ROOT/'protocol'/b/f'{ds}.csv', delimiter=',', dtype=int)-1
            for j, perm in enumerate(idx.T, 1):
                a.check(np.array_equal(np.sort(perm), np.arange(len(y))), 'permutation')
                i, v, u = np.split(perm, cuts)
                x = d['X'][i]
                used = len(np.unique(x.nonzero()[1])) if text else np.count_nonzero(x.any(0))
                for arm in ARMS:
                    path = folder/'penalty'/f'{ds}_{b}_{j}_{arm}.mat'
                    item = io.loadmat(path, simplify_cells=True)
                    a.check(item['seed']==16+j and item['arm']==arm, str(path))
                    for k, indices in zip('IJT', (i,v,u)):
                        a.check(np.array_equal(item[k], indices+1), 'saved partition')
                    a.close(item['widths'], [r,s,r*s], 'core widths')
                    a.check(len(item['h']) == len(GRID), 'grid size')
                    key = dict(dataset=ds, block=b, split=j, arm=arm)
                    records = [candidate(key, t, z, y[i], y[v], (r,len(i)+1,used+1), (r,s,r*s))
                               for t,z in enumerate(item['h'],1)]
                    candidates.extend(records)
                    ix = choose(records)
                    a.close(item['ix'], ix, 'selected indices')
                    for mode, name in enumerate(PICKS):
                        index = ix[mode]
                        pred, h = item['S'][:,:,mode], item['H'][:,:,mode]
                        rule = item['h'][index-1]['rule']
                        a.check(np.array_equal(h, a.decide(pred,rule)), 'test decision')
                        m = a.five(a.evaluate(y[u], pred, rule))
                        selected.append(dict(**key, pick=name, index=index, **m))
    return candidates, selected


def identity(row):
    return row['dataset'], row['block'], int(row['split']), row['arm']


def validate(candidates, selected, blocks):
    candidates_ix = {(identity(t),int(t['index'])): t for t in candidates}
    sel = {(identity(t), t['pick']):t for t in selected}
    expected = len(DATA)*len(blocks)*5*len(ARMS)
    a.check(len(candidates_ix)==len(candidates)==expected*len(GRID) and
            len(sel)==len(selected)==expected*len(PICKS), 'duplicate or incomplete panel')
    for ds, block, split, arm in product(DATA,blocks,range(1,6),ARMS):
        key = ds,block,split,arm
        rows = []
        for j, ratio in enumerate(GRID,1):
            c = candidates_ix[key,j]
            ref = candidates_ix[(ds,block,split,'p22'),j]
            a.check(float(c['ratio'])==ratio and float(c['weight'])>0, 'cost grid')
            for k in ('initial_loss','initial','cost_A','cost_B','cost_C','start_A','start_B','start_C'):
                a.check(np.isclose(float(c[k]),float(ref[k]),atol=1e-9,rtol=1e-8), 'matched '+k)
            cost = sum(float(c['cost_'+k]) for k in 'ABC')
            a.check(np.isclose(float(c['initial']),float(c['initial_loss'])+ratio*cost,
                               rtol=1e-8,atol=1e-9), 'initial regularization')
            a.check(0<=float(c['loss'])<=float(c['final'])+a.EPS and
                    float(c['final']) <= float(c['initial'])+a.EPS and
                    1<=int(c['steps'])<=(7 if ds=='genbase' else 35) and
                    0<=float(c['quality'])<=1, 'invalid training log')
            rates = np.array([float(c['zero_'+k]) for k in 'ABC'])
            deleted = [int(c['empty_'+k]) for k in 'ABC']
            a.check(np.all((0<=rates)&(rates<=1)) and min(deleted)>=0, 'support range')
            n, active, common = [int(c[k]) for k in ('local_rows','active_local_rows','active_global')]
            a.check(0 <= active <= n and common in (0,1) and
                    n+1-active-common==deleted[1], 'local group count')
            ok = not any(deleted) and np.all(rates>=BUDGET-1e-12)
            a.check(bool(ok)==int(c['feasible']), 'support selection')
            rows.append(c)
        chosen = {}
        for name, index in zip(PICKS,choose(rows)):
            z = sel[key,name]
            a.check(int(z['index'])==index, 'winner')
            values = [float(z[k]) for k in a.KEYS]
            a.check(all(0<=v<=1 for v in values), 'metric range')
            if index in chosen:
                a.close(values,chosen[index],'shared predictions')
            chosen[index] = values
    return candidates_ix, sel


def summarize(candidates, selected, blocks):
    log, fits = validate(candidates, selected, blocks)
    table = {(r['dataset'],r['variant']):r for r in a.load(a.ROOT/'protocol/table_iv.csv')}
    summary = []
    panels = [(b,[b]) for b in blocks]
    if len(blocks)>1:
        panels.append(('all10',blocks))
    for label, group in panels:
        for ds,arm,pick in product(DATA,ARMS,PICKS):
            keys = [(ds,b,j,arm) for b in group for j in range(1,6)]
            rawfits = [fits[k,pick] for k in keys]
            rows = [log[k,int(f['index'])] for k,f in zip(keys,rawfits)]
            row = dict(dataset=ds,block=label,arm=arm,pick=pick,n=len(keys),
                       feasible=sum(int(t['feasible']) for t in rows),
                       all_groups=sum(not any(int(t['empty_'+k]) for k in 'ABC') for t in rows))
            row['global_fits'] = sum(int(t['active_global']) for t in rows)
            row['no_local_fits'] = sum(int(t['active_local_rows'])==0 for t in rows)
            row['mean_local_retained'] = mean(int(t['active_local_rows'])/int(t['local_rows']) for t in rows)
            for k in 'ABC':
                row['empty_'+k] = mean(int(t['empty_'+k]) for t in rows)
                zz = [float(t['zero_'+k]) for t in rows]
                row['zero_'+k] = mean(zz)
                row['min_zero_'+k] = min(zz)
            for k in a.KEYS:
                values = [float(x[k]) for x in rawfits]
                row[k], row[k+'_sd'] = mean(values), stdev(values)
                row[k+'_pass'] = ('' if arm=='ridge' else
                                  int(row[k] >= float(table[ds,arm]['auc' if k=='auc_label' else k])))
            summary.append(row)
        for pick in PICKS:
            data = {(r['dataset'],r['arm']):r for r in summary if r['block']==label and r['pick']==pick}
            counts = [sum(data[d,t]['feasible'] for d in DATA) for t in ARMS]
            kept = [sum(data[d,t]['all_groups'] for d in DATA) for t in ARMS]
            print(label,pick,'feasible',counts,'kept all groups',kept)
            for auc in ('auc','auc_label'):
                dims = ('acc',auc,'macro','micro')
                passed = sum(data[d,t][k+'_pass'] for d,t,k in product(DATA,ARMS[:-1],dims))
                wins = [sum(data[d,'p22'][k] > data[d,t][k]+a.EPS for d,k in product(DATA,dims))
                        for t in ARMS[1:]]
                leaders = sum(data[d,'p22'][k]>max(data[d,t][k] for t in ARMS[1:-1])+a.EPS
                              for d,k in product(DATA,dims))
                print(label,pick,auc,passed,'/48 p22 > each control',wins,'strict among four',leaders)
    return summary


def sensitivity(folder, candidates, blocks):
    path = folder/'penalty_support.csv'
    if not path.exists():
        print('Optional training-only sensitivity absent.')
        return
    rows = [r for r in a.load(path) if r['block'] in blocks]
    grid = (1.,1.25,1.5,2.)
    base = {identity(t): t for t in candidates if t['dataset']=='emotions' and float(t['ratio'])==1}
    idx = {(identity(t), float(t['ratio'])):t for t in rows}
    a.check(len(rows)==len(idx)==len(base)*len(grid), 'sensitivity coverage')
    for key, t in base.items():
        for ratio in grid:
            r = idx[key,ratio]
            a.close(float(r['weight']),ratio*float(t['weight']),'sensitivity weight')
            expected = float(t['initial_loss']) + ratio*sum(float(t['cost_'+k]) for k in 'ABC')
            a.check(np.isclose(float(r['initial']), expected, atol=1e-8, rtol=1e-8), 'matched penalty')
            a.check(0<=float(r['final'])<=float(r['initial']) and
                    0<int(r['steps'])<=35, 'sensitivity descent')
            z = np.array([float(r['zero_'+k]) for k in 'ABC'])
            e = [int(r['empty_'+k]) for k in 'ABC']
            a.check(np.all((0 <= z)&(z<=1)) and min(e)>=0, 'support range')
            ok = not any(e) and np.all(z>=BUDGET-1e-12)
            a.check(int(r['feasible'])==bool(ok),'sensitivity support')
            if ratio==1:
                for name in ('initial','final','steps','feasible','empty_A','empty_B','empty_C',
                             'zero_A','zero_B','zero_C'):
                    a.check(np.isclose(float(r[name]),float(t[name]),atol=1e-9,rtol=1e-8),'anchor')
    for b in blocks:
        for ratio in grid:
            print(b,'training-only',ratio,
                  [sum(int(idx[('emotions',b,j,arm),ratio]['feasible']) for j in range(1,6))
                   for arm in ARMS])
        print(b,'training-only any',
              [sum(any(int(idx[('emotions',b,j,arm),rr]['feasible']) for rr in grid)
                   for j in range(1,6)) for arm in ARMS])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,default=a.ROOT/'results/v10')
    p.add_argument('--summary-only',action='store_true')
    p.add_argument('--block',choices=BLOCKS)
    args = p.parse_args()
    folder = args.directory
    blocks = (args.block,) if args.block else BLOCKS
    paths = [folder/f'penalty_{s}.csv' for s in ('candidates','fits','summary')]
    if args.summary_only:
        cands,picks = map(a.load,paths[:2])
    else:
        cands,picks = raw(folder,blocks)
    result = summarize(cands,picks,blocks)
    sensitivity(folder,cands,blocks)
    if not args.summary_only:
        a.save(paths[0],cands)
        a.save(paths[1],picks)
    a.save(paths[2],result)
