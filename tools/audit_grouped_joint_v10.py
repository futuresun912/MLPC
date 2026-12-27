"""Exact-duplicate-disjoint Genbase stress test, separate from paper splits.

All copies of an input vector are assigned together. The largest group
contains 149 rows, so identical fold sizes cannot be imposed. An undefined
label AUC is recorded as NaN and omitted from the valid-fold mean.
"""
import argparse
import math
from pathlib import Path
from statistics import mean, stdev
import warnings
import numpy as np
from scipy import io,sparse

if __package__:
    from . import audit_joint_v10 as main
else:
    import audit_joint_v10 as main

a = main.a


def assign(x):
    x = x.toarray() if sparse.issparse(x) else x
    _, first, ids, counts = np.unique(x,axis=0,return_index=True,return_inverse=True,
                                      return_counts=True)
    bins = np.zeros(5,dtype=int)
    groups = np.empty(len(counts),dtype=int)
    for group in np.lexsort((first,-counts)):
        place = np.argmin(bins)
        groups[group] = place+1
        bins[place] += counts[group]
    return groups[ids.ravel()],ids.ravel()


def collect(folder):
    data = io.loadmat(a.ROOT/'data/genbase.mat',variable_names=['X','Y'])
    x,y = data['X'],data['Y']
    y = np.asarray(y.toarray() if sparse.issparse(y) else y,dtype=bool)
    fold,ids = assign(x)
    a.check(len(np.unique(ids))==206 and len(y)==662,'Genbase groups')
    rows,counts = [],[]
    for j in range(1,6):
        v = j%5+1
        train,val,test = [np.flatnonzero(q) for q in
                          ((fold!=j)&(fold!=v),fold==v,fold==j)]
        tr,va,te = [set(ids[q]) for q in (train,val,test)]
        a.check(sum(map(len,(tr,va,te)))==206 and not tr & va and
                not tr & te and not va & te,'duplicate leakage')
        valid = int(np.ptp(y[test].astype(int),axis=0).sum())
        unseen = ~y[train].any(0)
        meta = dict(train_n=len(train),val_n=len(val),test_n=len(test),
                    train_groups=len(tr),val_groups=len(va),test_groups=len(te),
                    cold_labels=int(unseen.sum()),valid_auc_labels=valid,
                    cold_hits=int(y[test][:,unseen].sum()),positives=int(y[test].sum()))
        for mode in main.MODES:
            path = folder/'joint_groups'/f'genbase_grouped_{j}_{mode}.mat'
            with warnings.catch_warnings():
                if not valid:
                    warnings.filterwarnings('ignore','Mean of empty slice',RuntimeWarning)
                    warnings.filterwarnings('ignore','invalid value encountered in scalar divide',RuntimeWarning)
                scores = main.collect_one(path,'genbase','grouped',j,mode,(train,val,test),x,y)
            # Main audit also checks all frozen intervention scores.
            rows.append(dict(**scores[0],**meta))
            binary = io.loadmat(path,variable_names=['H'])['H'].astype(bool)
            ytest = y[test]
            for k,(tp,true,pred) in enumerate(zip((binary & ytest).sum(0),ytest.sum(0),binary.sum(0)),1):
                counts.append(dict(split=j,arm=mode,label=k,tp=int(tp),actual=int(true),predicted=int(pred)))
    return rows,counts


def pooled(rows,counts):
    # Every row is predicted once. Combine counts before taking macro F1
    # so each class can be evaluated even if an individual fold lacks it.
    keyed = {(int(r['split']),r['arm'],int(r['label'])):r for r in counts}
    a.check(len(counts)==len(keyed)==405,'label counts')
    pooled_rows = []
    for arm in main.MODES:
        totals = np.zeros((27,3),dtype=int)
        selected = [r for r in rows if r['arm']==arm]
        def f1(z):
            tp,actual,pred = z.T
            return np.mean(2*tp/(actual+pred).clip(min=1)),2*tp.sum()/max(1,actual.sum()+pred.sum())
        for r in selected:
            j = int(r['split'])
            z = np.array([[int(keyed[j,arm,k][col]) for col in ('tp','actual','predicted')]
                          for k in range(1,28)])
            a.check(np.all(z>=0) and z.max()<=int(r['test_n']) and
                    np.all(z[:,0]<=z[:,1:].min(1)) and z[:,1].sum()==int(r['positives']),'label totals')
            a.close(f1(z),[float(r['macro']),float(r['micro'])],'fold F1 from counts')
            totals += z
        macro,micro = f1(totals)
        def avg(k):
            return sum(float(r[k])*int(r['test_n']) for r in selected)/662
        pooled_rows.append(dict(arm=arm,rows=662,groups=206,acc=avg('acc'),auc=avg('auc'),
                                macro=macro,micro=micro,mse=avg('mse')))
    return pooled_rows


def summarize(rows):
    index = {(int(r['split']),r['arm']):r for r in rows}
    a.check(len(index)==len(rows)==15,'five matched sets of three')
    for j in range(1,6):
        cur = index[j,'joint']
        for mode in main.MODES:
            r = index[j,mode]
            for field in ('train_n','val_n','test_n','train_groups','val_groups','test_groups',
                          'cold_labels','valid_auc_labels','cold_hits','positives'):
                a.check(cur[field]==r[field],'matched composition')
            a.check(int(r['recipe'])==7 and int(r['seed'])==16+j,'matched recipe')
            a.check(all(float(r[k])>=t-a.EPS for k,t in zip('ABC',(.75,2/3,.75))),'sparsity')
            a.check(all(0<=float(r[k])<=1 for k in a.KEYS[:4]),'metrics')
            label = float(r['auc_label'])
            a.check((0<=label<=1) if int(r['valid_auc_labels']) else math.isnan(label),'AUC')
    summary = []
    for mode in main.MODES:
        m = [index[j,mode] for j in range(1,6)]
        a.check(sum(int(r['test_n']) for r in m)==662 and
                sum(int(r['test_groups']) for r in m)==206,'OOF coverage')
        for k in main.KEYS:
            v = [float(r[k]) for r in m if math.isfinite(float(r[k]))]
            summary.append(dict(arm=mode,metric=k,valid_folds=len(v),fold_mean=mean(v),
                                fold_sd=stdev(v),worst=max(v) if k=='mse' else min(v)))
    return summary


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,default=main.FOLDER)
    p.add_argument('--summary-only',action='store_true')
    args = p.parse_args()
    f = args.directory/'joint_grouped.csv'
    c = args.directory/'joint_grouped_counts.csv'
    rows,counts = (a.load(f),a.load(c)) if args.summary_only else collect(args.directory)
    summary = summarize(rows)
    oof = pooled(rows,counts)
    if not args.summary_only:
        a.save(f,rows)
        a.save(c,counts)
    a.save(args.directory/'joint_grouped_oof.csv',oof)
    a.save(args.directory/'joint_grouped_summary.csv',summary)
    for r in summary:
        if r['arm']=='joint':
            print(r['metric'],r['valid_folds'],r['fold_mean'])
