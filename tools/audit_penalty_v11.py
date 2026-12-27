"""Check the V11 first-feasible policy separately from extended Table IV.

Read the saved (2,2) cores to replay the loss, penalty, query weights,
64 Weber steps and test scores. For every arm verify the common initial
cost, rule calibration, stopping decision and both test readouts.
--summary-only checks the public logs without the datasets or MAT files.
"""
import argparse
from itertools import product
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy import io, sparse

if __package__:
    from . import audit_penalty_v10 as prev, audit_holdout_v8 as holdout
else:
    import audit_penalty_v10 as prev
    import audit_holdout_v8 as holdout

a = prev.a
GRID = (1., 1.25, .8, 1.125, 8/9, 1.5, 2/3, 2., .5)
BLOCKS = ('v11','v10','v9')
PICKS = ('anchor','policy')


def arms(block):
    return prev.ARMS if block=='v11' else ('p22',)


def dense(x):
    return x.toarray() if sparse.issparse(x) else np.asarray(x, dtype=float)


def design(x, train):
    u = dense(x).astype(float)
    keep = np.any(u[train], axis=0)
    if sparse.issparse(x):
        norm = u / np.linalg.norm(u, axis=1, keepdims=True).clip(min=1e-12)
        z = norm[:,keep]
    else:
        u = u[:,keep]
        sd = u[train].std(axis=0, ddof=1)
        sd[sd<1e-10] = 1
        norm = z = ((u-u[train].mean(axis=0))/(10*sd)).clip(-6,6)
    norm = norm/np.linalg.norm(norm, axis=1, keepdims=True).clip(min=np.finfo(float).eps)
    return np.column_stack((z,np.full(len(z),.1))),norm


def weber(B, ids, weights, G):
    eps = np.finfo(float).eps
    w = weights/weights.sum(axis=1,keepdims=True).clip(min=eps)
    sites = B[ids]
    x = np.einsum('nks,nk->ns',sites,w)
    cutoff = 1e-12*max(1,np.sqrt(np.linalg.norm(G)))
    def length(v):
        return np.sqrt(np.maximum(0,((v@G)*v).sum(axis=-1)))
    for _ in range(64):
        dist = length(sites-x[:,None,:])
        hit = dist<=cutoff
        a = np.divide(w,dist,out=np.zeros_like(w),where=~hit)
        den = a.sum(axis=1)
        step = np.einsum('nks,nk->ns',sites,a)/den[:,None].clip(min=eps)-x
        mass = (w*hit).sum(axis=1)
        factor = np.maximum(0,1-mass/(den*length(step)).clip(min=eps))
        x += np.where(den>0,factor,0)[:,None]*step
    return x


def replay(record, h, z, norm, train, test, y):
    """Verify the (2,2) tensors exactly as fitted, with no tolerance mask."""
    fit = record['fit']
    A,B,C = (dense(fit[k]) for k in 'ABC')
    r,s = A.shape[1],B.shape[1]
    reg = 0.
    for U,occ in zip((A,B,C),h['occ']):
        a.check(np.array_equal(np.count_nonzero(U,axis=1),occ),'core support')
        reg += np.square(np.abs(U).sum(axis=1)).sum()
    def scores(idx, codes):
        slices = (z[idx]@C).reshape(len(idx),s,r)
        return np.einsum('nsr,ns->nr',slices,codes+B[-1])@A.T
    loss = np.square(scores(train,B[:-1])-y[train]).sum()
    a.close(loss,h['loss'],'training loss')
    a.close(loss+h['lambda']*reg,h['objective'][-1],'regularized objective')
    # Neighbor IDs are stored for deterministic handling of similarity ties.
    ids = fit['neighbors'].astype(int)-1
    a.check(ids.shape==(len(test),5) and np.all((ids>=0)&(ids<len(train)))
            and np.all(np.diff(np.sort(ids,axis=1),axis=1)>0),'five distinct neighbors')
    sim = norm[test]@norm[train].T
    selected = np.take_along_axis(sim,ids,axis=1)
    a.close(selected, np.sort(sim,axis=1)[:,-5:][:,::-1], 'top cosines')
    a.close(selected.clip(min=0),fit['weights'],'neighbor weights')
    # Contract explicit label-by-feature maps to form the Frobenius metric.
    F = C.reshape(len(C),s,r)@A.T
    gram = np.einsum('dsr,dtr->st',F,F)
    q = weber(B,ids,fit['weights'],gram)
    a.close(q,fit['query'],'Weber coefficients')
    a.close(scores(test,q),record['S'],'(2,2) test scores')


def collect(folder):
    candidates,fits = [],[]
    for ds in prev.DATA:
        d = io.loadmat(a.ROOT/'data'/f'{ds}.mat',variable_names=['X','Y'])
        x,y = d['X'],dense(d['Y']).astype(bool)
        cuts = [round(len(y)*f) for f in (.6,.8)]
        r,s = y.shape[1],6 if sparse.issparse(x) else 10
        for block in BLOCKS:
            for j,perm in enumerate(holdout.check_splits(ds,block),1):
                i,v,t = np.split(perm,cuts)
                z,norm = design(x,i)
                for arm in arms(block):
                    key = dict(dataset=ds,block=block,split=j,arm=arm)
                    path = folder/'penalty'/f'{ds}_{block}_{j}_{arm}.mat'
                    rec = io.loadmat(path,simplify_cells=True)
                    a.check(rec['seed']==16+j and rec['arm']==arm,str(path))
                    for k,idx in zip('IJT',(i,v,t)):
                        a.check(np.array_equal(rec[k],idx+1),'partition')
                    log = rec['h'] if isinstance(rec['h'],list) else [rec['h']]
                    for k,h in enumerate(log,1):
                        candidates.append(prev.candidate(key,k,h,y[i],y[v],
                                            (r,len(i)+1,z.shape[1]),(r,s,r*s)))
                    ix = int(rec['ix'])
                    a.check(1<=ix<=len(log),'policy index')
                    if arm=='p22':
                        replay(rec,log[ix-1],z,norm,i,t,y)
                    if ix==1:
                        a.close(rec['S'],rec['S0'],'shared fit')
                    for pick,k,suffix in zip(PICKS,(1,ix),('0','')):
                        pred = rec['S'+suffix]
                        rule = log[k-1]['rule']
                        a.check(np.array_equal(rec['H'+suffix],a.decide(pred,rule)),'decisions')
                        scores = a.five(a.evaluate(y[t],pred,rule))
                        fits.append(dict(**key,pick=pick,index=k,**scores))
    return candidates,fits


def path_choice(rows):
    """First feasible, or the initial point after exhausting the grid."""
    a.check(1<=len(rows)<=len(GRID),'search length')
    for k,row in enumerate(rows,1):
        a.check(int(row['index'])==k and float(row['ratio'])==GRID[k-1],'search order')
        zeros = np.array([float(row['zero_'+n]) for n in 'ABC'])
        empty = [int(row['empty_'+n]) for n in 'ABC']
        a.check(min(empty)>=0 and np.all((zeros>=0)&(zeros<=1)), 'support range')
        ok = not any(empty) and np.all(zeros>=prev.BUDGET-1e-12)
        a.check(int(row['feasible'])==ok and (not ok or k==len(rows)),'first feasible')
        a.check(0<=float(row['final'])<=float(row['initial'])+a.EPS and
                1<=int(row['steps'])<=35,'training trajectory')
    a.check(ok or len(rows)==len(GRID),'premature termination')
    return len(rows) if ok else 1


def validate(candidates,fits):
    groups = {(ds,b,j,arm):[] for ds,b,j in product(prev.DATA,BLOCKS,range(1,6))
              for arm in arms(b)}
    for row in candidates:
        groups[prev.identity(row)].append(row)
    scores = {(prev.identity(row),row['pick']):row for row in fits}
    a.check(len(scores)==len(fits)==len(groups)*2,'fit coverage')
    chosen = {}
    for key,rows in groups.items():
        ix = path_choice(rows)
        ref = groups[(*key[:3],'p22')][0]
        fields = ('initial_loss','cost_A','cost_B','cost_C')
        reference = [float(ref[k]) for k in fields]
        for row in rows:
            a.check(np.allclose([float(row[k]) for k in fields],reference,atol=1e-10,rtol=1e-10),
                    'matched initial loss and penalties')
            a.check(all(float(row['start_'+k])==0. for k in 'ABC'),'dense initial cores')
            ratio = float(row['ratio'])
            a.check(float(row['weight'])>0 and np.isclose(float(row['weight']),
                    ratio*float(rows[0]['weight']),atol=1e-12,rtol=1e-10),'regularization path')
            a.check(np.isclose(float(row['initial']),reference[0]+ratio*sum(reference[1:]),
                               rtol=1e-8,atol=1e-9),'initial objective')
            a.check(0<=float(row['quality'])<=1 and 0<=float(row['loss'])<=float(row['final'])+a.EPS
                    and (key[0]!='genbase' or int(row['steps'])<=7),'training log')
            n,active,global_on = [int(row[k]) for k in ('local_rows','active_local_rows','active_global')]
            a.check(0<=active<=n and global_on in (0,1)
                    and n+1-active-global_on==int(row['empty_B']),'sample rows')
        for pick,k in zip(PICKS,(1,ix)):
            fit = scores[key,pick]
            a.check(int(fit['index'])==k and all(0<=float(fit[f])<=1 for f in a.KEYS),'readout')
            if ix==1:
                a.close([float(fit[f]) for f in a.KEYS],
                        [float(scores[key,'anchor'][f]) for f in a.KEYS],'same scores')
            chosen[key,pick] = dict(**rows[k-1],trials=1 if pick=='anchor' else len(rows),
                                    **{f:float(fit[f]) for f in a.KEYS})
    return chosen


def summarize(candidates,fits):
    chosen = validate(candidates,fits)
    targets = {(r['dataset'],r['variant']):r for r in a.load(a.ROOT/'protocol/table_iv.csv')}
    summary = []
    for label in (*BLOCKS,'all15'):
        group = BLOCKS if label=='all15' else [label]
        for ds,arm,pick in product(prev.DATA,arms(label),PICKS):
            keys = [(ds,b,j,arm) for b in group for j in range(1,6)]
            rows = [chosen[k,pick] for k in keys]
            out = dict(block=label,dataset=ds,arm=arm,pick=pick,n=len(rows),
                       trials=sum(r['trials'] for r in rows),
                       changed=sum(int(r['index'])!=1 for r in rows),
                       feasible=sum(int(r['feasible']) for r in rows),
                       all_groups=sum(not any(int(r['empty_'+k]) for k in 'ABC') for r in rows),
                       no_local=sum(int(r['active_local_rows'])==0 for r in rows))
            for name in 'ABC':
                z = [float(r['zero_'+name]) for r in rows]
                out['zero_'+name],out['min_zero_'+name] = mean(z),min(z)
            for name in a.KEYS:
                v = [r[name] for r in rows]
                out[name],out[name+'_sd'] = mean(v),stdev(v)
                out[name+'_delta'] = mean(x-chosen[k,'anchor'][name] for x,k in zip(v,keys))
                if arm=='ridge':
                    out[name+'_pass'] = ''
                else:
                    target = float(targets[ds,arm]['auc' if name=='auc_label' else name])
                    out[name+'_pass'] = int(out[name]>=target)
            summary.append(out)
        for pick in PICKS:
            rows = [r for r in summary if r['block']==label and r['pick']==pick]
            counts = [sum(r['feasible'] for r in rows if r['arm']==arm) for arm in arms(label)]
            primary = [r for r in rows if r['arm']=='p22']
            passed = [sum(r[k+'_pass'] for r in primary for k in ('acc',auc,'macro','micro'))
                      for auc in ('auc','auc_label')]
            print(label,pick,'feasible',counts,'(2,2) means /12',passed)
    return summary


def stress(path):
    if not path.exists():
        print('Optional training-only stress test absent.')
        return
    groups = {k:[] for k in product(range(1,6),range(62001,62021))}
    for row in a.load(path):
        groups[int(row['split']),int(row['seed'])].append(row)
    selected = [rows[path_choice(rows)-1] for rows in groups.values()]
    print('Emotions stress, anchor and policy',sum(int(rows[0]['feasible']) for rows in groups.values()),
          sum(int(row['feasible']) for row in selected),'out of 100, trials',sum(map(len,groups.values())))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,default=a.ROOT/'results/v11')
    parser.add_argument('--summary-only',action='store_true')
    args = parser.parse_args()
    dest = args.directory
    tables = [dest/f'penalty_{s}.csv' for s in ('candidates','fits','summary')]
    if args.summary_only:
        logs,readouts = map(a.load,tables[:2])
    else:
        logs,readouts = collect(dest)
    result = summarize(logs,readouts)
    stress(dest/'penalty_stress.csv')
    if not args.summary_only:
        a.save(tables[0],logs)
        a.save(tables[1],readouts)
    a.save(tables[2],result)
