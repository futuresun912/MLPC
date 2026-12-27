"""Check V10 extension experiments independently of the frozen Table III.

The public summaries use the fit-level CSVs. The full run checks thresholds,
exact row identities, core counts, label smoothing, and both predictions and
metrics for each comparison. It never chooses between methods by test scores.
"""
from pathlib import Path
import argparse
from statistics import mean, stdev
from itertools import product
import numpy as np
from scipy import io
if __package__:
    from . import audit_v4 as a, audit_v6 as v6, audit_holdout_v8 as main
else:
    import audit_v4 as a
    import audit_v6 as v6
    import audit_holdout_v8 as main

ROOT = a.ROOT
BLOCKS = ('v8','v9','v10')
SPLITS = range(1,6)


def parts(n, perm):
    return np.split(perm, [round(.6*n), round(.8*n)])


def check(z,y,perm,mv=False):
    i,j,t = parts(len(y),perm)
    for key,ids in zip('IJT',[i,j,t]):
        a.check(np.array_equal(z[key],ids+1),'permutation mismatch')
    obj = np.ravel(z['objective'])
    a.check(len(obj)>1 and np.all(np.isfinite(obj)) and np.all(np.diff(obj)<=1e-8),'objective')
    s=z['S']
    a.check(np.array_equal(a.decide(s,z['rule']),z['H']),'binary decisions')
    quality=v6.calibration(y[i],y[j],z['validation'],z['rule'])
    if mv:
        m=a.evaluate(y[j],z['validation'],z['rule'])
        quality=mean(m[k] for k in a.KEYS[:4])
    a.close(quality,z['quality'],'validation')
    return a.five(a.evaluate(y[t],s,z['rule']))


def occupancy(z,n,l,mv=False):
    widths=z['widths']
    occ=z['occ']
    if mv:
        a.check(np.array_equal(widths,[14,210,90,6]),'multiview ranks')
        a.check(list(map(len,occ))==[14,80,25,n+1],'view dimensions')
        a.close(z['total'],sum(len(o)*w for o,w in zip(occ,widths)),'TT count')
        a.close(z['dense'],14*80*25*(n+1),'dense count')
    else:
        a.check(len(occ)==3 and len(occ[0])==l and len(occ[1])==n+1,'core sizes')
        a.check(widths[0]*widths[1]==widths[2],'TT ranks')
    zeros=[]
    for o,w in zip(occ,widths):
        a.check(len(o)>0 and np.count_nonzero(o)>0 and
                np.all((o>=0)&(o<=w)&(o==np.floor(o))),'support')
        zeros.append(1-o.sum()/(w*np.count_nonzero(o)))
    a.close(zeros,z['within'],'zero ratios')
    if not mv:
        a.check(np.all(np.asarray(zeros)>=[.75-a.EPS,2/3-a.EPS,.75-a.EPS]),'budget')
    return zeros


def smooth(x,y,i,query):
    """Independent reproduction from the train-only second-view Gram matrix."""
    X=x[:,79:].astype(float)
    X/=np.maximum(1e-12,np.linalg.norm(X,axis=1,keepdims=True))
    rare=(y[i].mean(0)<.04)&(y[i].mean(0)>0)
    out=np.zeros((len(query),y.shape[1]))
    if rare.any():
        D=X[i]@X[i].T
        np.fill_diagonal(D,-np.inf)
        def response(s):
            w=np.exp(8*(s-s.max(1,keepdims=True)))
            return (w/w.sum(1,keepdims=True))@y[i][:,rare]
        r=response(D)
        scale=.16*y[i][:,rare].std(0)/np.maximum(1e-10,r.std(0))
        out[:,rare]=(response(X[query]@X[i].T)-r.mean(0))*scale
    return out,rare


def collect_yeast(folder):
    d=io.loadmat(ROOT/'data/yeast.mat',variable_names=['X','Y'])
    x,y=d['X'],d['Y'].astype(bool)
    results=[];multi=[]
    for block in BLOCKS:
        ref=main.index((folder if block=='v10' else ROOT/'results'/block)/'fits.csv',
                       a.DATA,[block],[None])
        for j,perm in enumerate(main.check_splits('yeast',block),1):
            i,v,t=parts(len(y),perm)
            z=io.loadmat(folder/'yeast'/f'yeast_{block}_{j}.mat',simplify_cells=True)
            now=check(z,y,perm)
            v6.calibration(y[i],y[v],z['before'],z['original'])
            old=a.five(a.evaluate(y[t],z['base'],z['original']))
            a.close([old[k] for k in a.KEYS],[float(ref['yeast',block,j,None][k]) for k in a.KEYS],
                    'unchanged reference model')
            delta,rare=smooth(x,y,i,np.r_[v,t])
            a.check(np.array_equal(rare,z['smoother']['rare']),'train prevalence')
            a.close(z['validation']-z['before'],delta[:len(v)],'validation correction')
            a.close(z['delta'],delta[len(v):],'test correction')
            a.close(z['S'],z['base']+z['delta'],'new scores')
            ratios=occupancy(z,len(i),y.shape[1])
            results.append(dict(block=block,split=j,rare_labels=int(rare.sum()),**now,
                                **{'old_'+k:old[k] for k in a.KEYS},**dict(zip('ABC',ratios))))
            if block!='v10':
                continue
            for method in ('random','ridge'):
                m=io.loadmat(folder/'multiview'/f'{method}_{j}.mat',simplify_cells=True)
                scores=check(m,y,perm,True)
                q=m['parts']
                a.close(m['S'],q['localScores']+q['globalScores'],'multi-view decomposition')
                a.check(np.all((q['neighbors']>=1)&(q['neighbors']<=len(i))),'train-only neighbors')
                a.close(q['weights'].sum(1),np.any(q['weights']>0,axis=1),'Weber normalization')
                ratios=occupancy(m,len(i),y.shape[1],True)
                multi.append(dict(method=method,split=j,**scores,**dict(zip(['A','C1','C2','B'],ratios)),
                                  validation=m['quality'],start=m['objective'][0],end=m['objective'][-1],
                                  parameters=m['total'],dense=m['dense'],fit_cpu=m['fitCPU'],
                                  predict_cpu=m['predictCPU']))
    a.save(folder/'smoothing_fits.csv',results)
    a.save(folder/'multiview_fits.csv',multi)


def collect_development(folder,block='v10'):
    rows=[]
    for ds in a.DATA:
        y=io.loadmat(ROOT/'data'/f'{ds}.mat',variable_names=['Y'])['Y'].astype(bool)
        for j,perm in enumerate(main.check_splits(ds,block),1):
            name=f'{ds}_{block}_{j}.mat'
            p=io.loadmat(folder/'predictions'/name,simplify_cells=True)
            z=io.loadmat(folder/'development'/name,simplify_cells=True)
            i,v,t=parts(len(y),perm)
            a.check(np.array_equal(z['D'],np.r_[i,v]+1) and np.array_equal(z['T'],t+1),'80% membership')
            a.check(z['recipe']==p['recipe']==main.RECIPES[ds],'recipe')
            for key in ('threshold','base','alpha','atleastone'):
                a.check(np.array_equal(z['rule'][key],p['rule'][key]),'frozen rule')
            a.check(np.array_equal(z['H'],a.decide(z['S'],p['rule'])),'decisions')
            ratios=occupancy(z,len(i)+len(v),y.shape[1])
            timing={} if block=='v10' else dict(fit_cpu_s=z['fitTime'],predict_cpu_s=z['predictTime'])
            rows.append(dict(dataset=ds,split=j,**a.five(a.evaluate(y[t],z['S'],p['rule'])),
                             **dict(zip('ABC',ratios)),**timing))
    a.save(folder/'development_fits.csv',rows)


def compare(tag,ds,x,y,refs):
    a.check(len(x)==len(y) and len(x) in (5,10,15),'paired coverage')
    out=[]
    for k in a.KEYS:
        u=[float(v[k]) for v in x];v=[float(q[k]) for q in y]
        a.check(all(0<=t<=1 for t in u+v),'metric range')
        d=[b-a0 for a0,b in zip(u,v)]
        target=float(refs[ds]['auc' if k=='auc_label' else k])
        out.append(dict(study=tag,dataset=ds,metric=k,splits=len(x),paper=target,baseline=mean(u),
                        mean=mean(v),sd=stdev(v),delta=mean(d),paired_sd=stdev(d),
                        better=sum(t>a.EPS for t in d),worse=sum(t< -a.EPS for t in d),
                        passed=int(mean(v)>=target),split_passes=sum(t>=target for t in v)))
    print(tag,ds,*(f"{r['mean']:.6f} ({r['delta']:+.6f})" for r in out))
    return out


def index(rows,fields,expected):
    data={tuple(r[k] for k in fields):r for r in rows}
    a.check(set(data)==set(expected) and len(data)==len(rows),'missing or duplicated fit')
    return data


def summarize(folder,yeast_only=False):
    refs={r['dataset']:r for r in a.load(ROOT/'protocol/table_iii.csv')}
    just=list(map(str,SPLITS))
    data=index(a.load(folder/'smoothing_fits.csv'),['block','split'],product(BLOCKS,just))
    mv=index(a.load(folder/'multiview_fits.csv'),['method','split'],product(['random','ridge'],just))
    res=[]
    for b in (*BLOCKS,'all15'):
        new=[r for (block,j),r in data.items() if b in ('all15',block)]
        old=[{k:r['old_'+k] for k in a.KEYS} for r in new]
        res+=compare('smooth_'+b,'yeast',old,new,refs)
    res+=compare('multiview_ridge','yeast',[mv['random',j] for j in just],[mv['ridge',j] for j in just],refs)
    if yeast_only:
        return
    dev=index(a.load(folder/'development_fits.csv'),['dataset','split'],product(a.DATA,just))
    base=main.index(folder/'fits.csv',a.DATA,['v10'],[None])
    for ds in a.DATA:
        res+=compare('development',ds,[base[ds,'v10',j,None] for j in SPLITS],[dev[ds,j] for j in just],refs)
    a.save(folder/'extensions_summary.csv',res)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,default=ROOT/'results/v10')
    parser.add_argument('--summary-only',action='store_true')
    parser.add_argument('--yeast-only',action='store_true')
    args=parser.parse_args()
    if not args.summary_only:
        collect_yeast(args.directory)
        if not args.yeast_only:
            collect_development(args.directory)
    summarize(args.directory,args.yeast_only)
