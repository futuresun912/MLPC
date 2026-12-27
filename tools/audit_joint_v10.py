"""Audit the V10 matched kernel / weighted vocabulary experiment.

Raw checks replay validation gains and rules, score decomposition, all
query-code permutations, the projected core budgets and test metrics.
The history check compares the V9 method only on its five overlapping
splits. Use --summary-only to rebuild from the public CSV files.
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

MODES = ('joint','global','local')
BLOCKS = ('v9','v10')
RECIPES = {'birds':4,'emotions':5,'genbase':7}
SPLITS = range(1,6)
CONTROLS = ('global','local','drop','pool','shuffle','raw')
KEYS = (*a.KEYS,'mse')
FOLDER = a.ROOT/'results/v10'


def pilot():
    data = a.load(FOLDER/'joint_pilot.csv')
    by = {(r['dataset'],r['arm'],int(r['recipe']),int(r['split'])):r for r in data}
    a.check(len(by)==len(data)==216,'pilot size')
    for ds in RECIPES:
        scores = [mean(float(by[ds,m,p,j][k]) for m in MODES for j in (1,2,3)
                       for k in a.KEYS) for p in range(1,9)]
        a.check(int(np.argmax(scores))+1 == RECIPES[ds],'historical pilot choice')


def validate_rule(rule,train,val,scores):
    """Check optimality on the same 66-rule threshold grid, allowing ties."""
    prior = train.mean(0)+.01
    prior /= prior.mean()
    one = train.any(1).all()
    bases = [i/40 for i in range(2,21)]+[.55,.60,.65]
    a.check(bool(rule['atleastone'])==one and rule['alpha'] in (0,.2,.4)
            and rule['base'] in bases,'threshold grid')
    a.close(rule['threshold'],rule['base']*prior**rule['alpha'],'validation thresholds')
    def objective(h):
        z = val & h
        hits = z.sum(0)
        return (np.mean(z.sum(1)/(val | h).sum(1).clip(min=1))+
                np.mean(2*hits/(val.sum(0)+h.sum(0)).clip(min=1))+
                2*hits.sum()/max(1,val.sum()+h.sum()))
    peak = max(objective(a.decide(scores,dict(atleastone=one,threshold=b*prior**e)))
               for e in (0,.2,.4) for b in bases)
    a.close(objective(a.decide(scores,rule)),peak,'validation optimum')


def collect_one(path,ds,block,j,mode,indices,x,y):
    z = io.loadmat(path,simplify_cells=True)
    a.check(z['arm']==mode and z['recipe']==RECIPES[ds] and z['seed']==16+j,'configuration')
    i,v,t = indices
    for key,rows in zip('IJT',indices):
        a.check(np.array_equal(z[key],rows+1),'partition')
    train,val,test = y[i],y[v],y[t]
    h,q,rule,g = z['h'],z['q'],z['rule'],float(z['gain'])
    a.check(np.all(np.isfinite(h['objective'])) and np.all(np.diff(h['objective'])<=1e-8),'objective')
    widths = z['widths']
    occ = list(z['occ'])
    a.check(len(occ)==3 and len(occ[0])==train.shape[1] and len(occ[1])==len(i)+1
            and list(widths)==[train.shape[1],10,10*train.shape[1]],'cores')
    a.check(all(np.all((u>=0)&(u<=w)) and u.any() for u,w in zip(occ,widths)),'occupancy')
    within = np.array([1-u.sum()/(np.count_nonzero(u)*w) for u,w in zip(occ,widths)])
    a.close(within,z['within'],'budget')
    if mode=='global':
        a.check(not np.any(occ[1][:-1]) and not np.any(q['local']) and g==1.,'global arm')
    if mode=='local':
        a.check(occ[1][-1]==0 and not np.any(q['globalScores']),'local arm')

    cold = ~train.any(0)
    rarity = None
    if sparse.issparse(x) and cold.any():
        rarity = 1/(.5+np.asarray((x[i]!=0).sum(0)).ravel())

    def offset(s,rows):
        if rarity is None:
            return s
        s = s.copy()
        n = ((x[rows]!=0)@rarity)/np.maximum(.05,.05+s.max(1))
        s[:,cold] = (n/(1+n)/(len(i)+2))[:,None]
        return s

    diff = h['local']-h['pool']
    resid = val-h['common']-h['pool']
    energy = (diff**2).sum()
    gain = 1.
    if energy > np.finfo(float).eps*max(1,(resid**2).sum()):
        gain = np.clip(((diff*resid).sum()/energy+.1)/1.1,0,1.5)
    a.close(g,gain,'gain')
    old = h['common']+h['local']
    new = old if g==1 else h['common']+(h['pool']+g*diff)
    a.close(h['mse'],[np.mean((val-b)**2) for b in (old,new)],'validation loss')
    a.close(h['scores'],offset(new,v),'validation readout')
    validate_rule(rule,train,val,h['scores'])
    u = q['globalScores']
    a.close(u+q['local'],q['raw'],'raw score')
    a.close(offset(q['raw'],t),z['S'],'score')
    a.check(np.array_equal(z['H'],a.decide(z['S'],rule)),'test decisions')
    reference = z['H'].astype(bool)
    metadata = dict(dataset=ds,block=block,split=j,recipe=int(z['recipe']),seed=int(z['seed']),
                    gain=g,base=rule['base'],alpha=rule['alpha'],**dict(zip('ABC',within)),
                    train_cpu=z['trainTime'],predict_cpu=z['queryTime'])
    def row(arm,s,rep=0):
        a.check(np.isfinite(s).all(),'prediction')
        binary = a.decide(s,rule)
        values = a.five(a.metrics(test,s,binary))
        return dict(**metadata,arm=arm,rep=rep,changed=int((binary!=reference).any(1).sum()),
                    **values,mse=float(np.mean((test-s)**2)))

    rows = [row(mode,z['S'])]
    if mode=='joint':
        ctrl = z['control']
        a.close(ctrl['drop'],offset(u,t),'drop')
        a.close(ctrl['pool'],offset(u+q['pool'],t),'pool')
        rows.extend([row('drop',ctrl['drop']),row('pool',ctrl['pool']),row('raw',q['raw'])])
        codes = q['Bquery']
        mat = ctrl['P'].reshape(len(t),codes.shape[1],train.shape[1])
        def contract(c):
            return np.sum(mat*c[:,:,None],axis=1)@ctrl['A'].T
        a.close(contract(codes),q['local'],'latent contraction')
        orders = ctrl['orders'].astype(int)-1
        a.check(orders.shape==(len(t),20) and
                (np.sort(orders,axis=0)==np.arange(len(t))[:,None]).all(),'permutations')
        for rep,perm in enumerate(orders.T,1):
            s = ctrl['scores'][:,:,rep-1]
            a.close(offset(u+contract(codes[perm]),t),s,'permuted score')
            rows.append(row('shuffle',s,rep))
    return rows


def collect(folder):
    records = []
    for ds in RECIPES:
        data = io.loadmat(a.ROOT/'data'/f'{ds}.mat',variable_names=['X','Y'])
        x,y = data['X'],data['Y']
        y = np.asarray(y.toarray() if sparse.issparse(y) else y,dtype=bool)
        for block in BLOCKS:
            idx = np.loadtxt(a.ROOT/'protocol'/block/f'{ds}.csv',dtype=int,delimiter=',')-1
            a.check(idx.shape==(len(y),5) and
                    np.all(np.sort(idx,axis=0)==np.arange(len(y))[:,None]),'permutation')
            for j in SPLITS:
                ids = np.split(idx[:,j-1],[round(.6*len(y)),round(.8*len(y))])
                for mode in MODES:
                    path = folder/'joint'/f'{ds}_{block}_{j}_{mode}.mat'
                    records.extend(collect_one(path,ds,block,j,mode,ids,x,y))
    return records


def summarize(rows):
    ix = {(r['dataset'],r['block'],int(r['split']),r['arm'],int(r['rep'])):r for r in rows}
    a.check(len(ix)==len(rows)==780,'coverage')
    for r in rows:
        a.check(all(float(r[k])>=z-a.EPS for k,z in zip('ABC',(.75,2/3,.75))),'sparsity')
        a.check(int(r['recipe'])==RECIPES[r['dataset']] and 0<=float(r['gain'])<=1.5,'fit')
        a.check(all(0<=float(r[k])<=1 for k in a.KEYS),'metric')
        if r['arm'] not in MODES:
            ref = ix[r['dataset'],r['block'],int(r['split']),'joint',0]
            a.check(all(r[k]==ref[k] for k in ('base','alpha','gain','seed','A','B','C')),'frozen fit')
    prior = {(r['dataset'],int(r['split'])):r for r in a.load(a.ROOT/'results/v9/personal.csv')
             if r['block']=='v9' and r['arm']=='joint'}
    out = []
    for tag,blocks in [('v9',['v9']),('v10',['v10']),('all10',BLOCKS)]:
        for ds in RECIPES:
            for key in KEYS:
                def series(arm):
                    if arm=='previous':
                        return [float(prior[ds,j][key]) for j in SPLITS]
                    reps = range(1,21) if arm=='shuffle' else [0]
                    return [mean(float(ix[ds,b,j,arm,k][key]) for k in reps)
                            for b in blocks for j in SPLITS]
                x = series('joint')
                for control in CONTROLS + (('previous',) if tag=='v9' else ()):
                    y = series(control)
                    sign = -1 if key=='mse' else 1
                    gap = [sign*(v-w) for v,w in zip(x,y)]
                    out.append(dict(block=tag,dataset=ds,metric=key,control=control,splits=len(x),
                                    joint_mean=mean(x),joint_sd=stdev(x),control_mean=mean(y),
                                    benefit=mean(gap),paired_sd=stdev(gap),
                                    wins=sum(d>a.EPS for d in gap),ties=sum(abs(d)<=a.EPS for d in gap),
                                    losses=sum(d< -a.EPS for d in gap)))
        for auc in ('auc','auc_label'):
            cells = [r for r in out if r['block']==tag and r['metric'] in ('acc',auc,'macro','micro')]
            wins = {k:{(r['dataset'],r['metric']) for r in cells if r['control']==k and
                       r['benefit']>a.EPS} for k in dict.fromkeys(r['control'] for r in cells)}
            print(tag,auc,{k:len(v) for k,v in wins.items()},'both',len(wins['global']&wins['local']))
    return out


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,default=FOLDER)
    parser.add_argument('--summary-only',action='store_true')
    args = parser.parse_args()
    pilot()
    fits = args.directory/'joint_fits.csv'
    records = a.load(fits) if args.summary_only else collect(args.directory)
    summary = summarize(records)
    if not args.summary_only:
        a.save(fits,records)
    a.save(args.directory/'joint_summary.csv',summary)
