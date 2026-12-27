"""Audit the frozen local-intercept extension against matched V10 fits.

Run after run_joint_v11() with --directory rerun/v11. Use --summary-only
to check the public fit table and regenerate the paired summary.
"""
import argparse
import warnings
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy import io, sparse
from scipy.special import softmax
if __package__:
    from . import audit_v4 as a, audit_joint_v10 as prior, audit_grouped_joint_v10 as grouped
else:
    import audit_v4 as a
    import audit_joint_v10 as prior
    import audit_grouped_joint_v10 as grouped

FOLDER=a.ROOT/'results/v11'
STUDY={'birds':(.15,48),'emotions':(.55,12),'genbase':(.35,12)}
BLOCKS=('v10','v11')
KEYS=(*a.KEYS,'mse')
CONTROLS=('global','local','previous','anchor','pooled','permuted')
SPLITS=range(1,6)


def pilot():
    # Public provenance of the final grid, after development of each map.
    rows=a.load(FOLDER/'joint_pilot.csv')
    lookup={(r['dataset'],int(r['split']),float(r['gain']),int(r['beta'])):r for r in rows}
    a.check(len(rows)==len(lookup)==180,'pilot coverage')
    for ds in STUDY:
        utility={}
        for beta in (6,12,24,48):
            for gain in (.15,.35,.55):
                scores=[float(lookup[ds,j,gain,beta][k]) for j in SPLITS for k in a.KEYS]
                a.check(all(0<=v<=1 for v in scores),'pilot validation metrics')
                utility[gain,beta]=mean(scores)
        a.check(max(utility,key=utility.get)==STUDY[ds],'frozen historical recipe')


def normalize(u):
    return u/np.maximum(1e-12,np.linalg.norm(u,axis=1,keepdims=True))


def codes_and_map(x,i,y):
    r=y.shape[1]
    cap=max(10,r+1)//3
    b=y.astype(float)
    order=np.argsort(-b/(1+y.sum(0)),axis=1,kind='stable')
    b[np.arange(len(y))[:,None],order[:,cap:]]=0
    b=b/(1+.02*b.sum(1)[:,None])
    if sparse.issparse(x):
        df=np.asarray((x[i]!=0).sum(0)).ravel()
        w=((x[i]!=0).T@y.astype(float))/np.sqrt(np.maximum(1,df))[:,None]
        w/=np.sqrt(np.maximum(1,y.sum(0)))
        u=x.toarray().astype(float)*np.sqrt(w.max(1))
        norm=np.linalg.norm(u,axis=1,keepdims=True)
        return b,normalize(u/np.sqrt(np.maximum(1e-12,norm))),1/(.5+df)
    u=x[:,x[i].any(0)].astype(float)
    scale=u[i].std(0,ddof=1)
    scale[scale<1e-10]=1
    u=np.tanh(np.clip((u-u[i].mean(0))/scale,-6,6))
    if not y.any(1).all():
        R=(y-y.mean(0))/np.sqrt(np.maximum(1,y.sum(0)))
        u*=np.sqrt(np.max(np.abs(u[i].T@R),axis=1))
    return b,normalize(u),None


def budget(z,widths,labels,n):
    occ=list(z['occ'])
    a.check(list(z['widths'])==widths and len(occ[0])==labels and len(occ[1])==n+1,'core shapes')
    a.check(len(occ)==3 and all(np.all((o>=0)&(o<=w)&(o==np.floor(o))) and o.any()
                                for o,w in zip(occ,widths)),'occupancy')
    zero=np.array([1-o.sum()/(w*np.count_nonzero(o)) for o,w in zip(occ,widths)])
    a.close(zero,z['within'],'support accounting')
    a.check(np.all(zero>=np.array([.75,2/3,.75])-a.EPS),'core budget')
    return dict(zip('ABC',zero))


def collect(path,ds,block,j,ids,x,y,counts=None):
    z=io.loadmat(path,simplify_cells=True)
    i,v,t=ids
    for k,w in zip('IJT',ids):
        a.check(np.array_equal(z[k],w+1),'wrong partition')
    train,val,test=y[i],y[v],y[t]
    n,r=train.shape
    g,beta=STUDY[ds]
    a.check(z['seed']==16+j and z['gain']==g and z['beta']==beta,'frozen recipe')
    a.check(np.all(np.isfinite(z['objective'])) and np.all(np.diff(z['objective'])<=1e-9),'descent')
    b,u,rarity=codes_and_map(x,i,train)
    a.close(z['codes'].toarray(),b,'local codes')
    s=max(10,r+1)
    packed=budget(z,[r,s,r*s],r,n)
    a.close(z['occ'][0],np.ones(r),'identity core')
    a.close(z['occ'][1],np.r_[np.count_nonzero(b,axis=1),1],'packed codes')
    glob=budget({k:z['base'+k[0].upper()+k[1:]] for k in ('occ','widths','within')},
                [r,10,r*10],r,n)
    cold=~train.any(0)
    def offset(S,rows):
        if rarity is not None and cold.any():
            S=S.copy()
            c=((x[rows]!=0)@rarity)/np.maximum(.05,.05+S.max(1))
            S[:,cold]=(c/(1+c)/(n+2))[:,None]
        return S
    for q,rows,S in ((z['val'],v,z['validation']),(z['q'],t,z['S'])):
        L=softmax(beta*(u[rows]@u[i].T),axis=1)@b
        G=q['common']
        a.close(q['local'],L,'training-only cosine softmax')
        a.close(q['globalOnly'],offset(G,rows),'global')
        a.close(q['anchorOnly'],offset(L,rows),'anchor')
        a.close(q['pooled'],offset((1-g)*G+g*b.mean(0),rows),'pooled')
        a.close(S,offset((1-g)*G+g*L,rows),'joint')
    a.check(np.array_equal(z['H'],a.decide(z['S'],z['rule'])),'test labels')
    prior.validate_rule(z['rule'],train,val,z['validation'])
    prior.validate_rule(z['globalRule'],train,val,z['val']['globalOnly'])
    prior.validate_rule(z['anchorRule'],train,val,z['val']['anchorOnly'])
    rows=[]
    def add(arm,S,rule,core,rep=0,record=None):
        a.check(np.all(np.isfinite(S)),'invalid score')
        H=a.decide(S,rule)
        metrics=a.five(a.metrics(test,S,H))
        if counts is not None:
            for k,(tp,actual,pred) in enumerate(zip((test&H).sum(0),test.sum(0),H.sum(0)),1):
                counts.append(dict(split=j,arm=arm,label=k,tp=int(tp),actual=int(actual),predicted=int(pred)))
        speed=dict(train_cpu=record['trainCPU'],predict_cpu=record['testCPU']) if record else {}
        rows.append(dict(dataset=ds,block=block,split=j,arm=arm,rep=rep,gain=g,beta=beta,
                         base=rule['base'],alpha=rule['alpha'],**core,**metrics,
                         mse=np.mean((S-test)**2),changed=np.any(H!=z['H'],axis=1).sum(),
                         train_cpu=speed.get('train_cpu',''),predict_cpu=speed.get('predict_cpu','')))
    add('joint',z['S'],z['rule'],packed,record=z)
    add('global',q['globalOnly'],z['globalRule'],glob)
    # Anchor-only and interventions reuse the same compiled model.
    add('anchor',q['anchorOnly'],z['anchorRule'],packed)
    add('pooled',q['pooled'],z['rule'],packed)
    for arm,name in [('local','local'),('joint','previous')]:
        ref=z['controls'][arm]
        zeros=budget(ref,[r,10,r*10],r,n)
        prior.validate_rule(ref['rule'],train,val,ref['validation'])
        add(name,ref['S'],ref['rule'],zeros,record=ref)
    if counts is not None:
        return rows
    # Shuffle only the transferred local intercepts across held-out queries.
    rng=np.random.default_rng(299000+j)
    for rep in range(1,21):
        S=offset((1-g)*q['common']+g*q['local'][rng.permutation(len(t))],t)
        add('permuted',S,z['rule'],packed,rep)
    return rows


def raw(folder):
    out=[]
    for ds in STUDY:
        data=io.loadmat(a.ROOT/'data'/f'{ds}.mat',variable_names=['X','Y'])
        x,y=data['X'],data['Y']
        y=(y.toarray() if sparse.issparse(y) else y).astype(bool)
        for block in BLOCKS:
            ix=np.loadtxt(a.ROOT/'protocol'/block/f'{ds}.csv',delimiter=',',dtype=int)-1
            a.check(ix.shape==(len(y),5) and np.all(np.sort(ix,axis=0)==np.arange(len(y))[:,None]),'indices')
            for j in SPLITS:
                ids=np.split(ix[:,j-1],[round(.6*len(y)),round(.8*len(y))])
                out.extend(collect(folder/'joint'/f'{ds}_{block}_{j}.mat',ds,block,j,ids,x,y))
    return out


def summarize(rows,compare=True):
    ix={(r['dataset'],r['block'],int(r['split']),r['arm'],int(r['rep'])):r for r in rows}
    a.check(len(ix)==len(rows)==780,'coverage')
    history={(r['dataset'],int(r['split']),r['arm']):r
             for r in a.load(a.ROOT/'results/v10/joint_fits.csv')
             if r['block']=='v10' and r['arm'] in ('joint','local','global')}
    for (ds,b,j,arm,rep),r in ix.items():
        a.check(all(0<=float(r[k])<=1 for k in a.KEYS) and 0<=float(r['mse'])<np.inf,'metrics')
        a.check((float(r['gain']),int(r['beta']))==STUDY[ds] and b in BLOCKS,'recipe')
        a.check(all(z-a.EPS<=float(r[k])<=1 for k,z in zip('ABC',(.75,2/3,.75))),'sparsity')
        if compare and b=='v10' and arm in ('previous','local','global'):
            record=history[ds,j,'joint' if arm=='previous' else arm]
            for k in KEYS:
                a.close(float(r[k]),float(record[k]),'historical control '+k)
        if arm in ('pooled','permuted'):
            a.check(all(r[k]==ix[ds,b,j,'joint',0][k] for k in ('base','alpha','A','B','C')),'fixed decision')
    out=[]
    refs={r['dataset']:r for r in a.load(a.ROOT/'protocol/table_iii.csv')}
    for tag,blocks in [('v11',['v11']),('v10',['v10']),('all10',BLOCKS)]:
        for ds in STUDY:
            for k in KEYS:
                def series(arm):
                    reps=range(1,21) if arm=='permuted' else (0,)
                    return [mean(float(ix[ds,b,j,arm,rep][k]) for rep in reps) for b in blocks for j in SPLITS]
                u=series('joint')
                target='' if k=='mse' else float(refs[ds]['auc' if k=='auc_label' else k])
                for arm in CONTROLS:
                    v=series(arm)
                    delta=[(x-y)*(-1 if k=='mse' else 1) for x,y in zip(u,v)]
                    out.append(dict(block=tag,dataset=ds,metric=k,control=arm,splits=len(u),
                                    joint_mean=mean(u),joint_sd=stdev(u),control_mean=mean(v),
                                    benefit=mean(delta),paired_sd=stdev(delta),wins=sum(x>a.EPS for x in delta),
                                    ties=sum(abs(x)<=a.EPS for x in delta),losses=sum(x< -a.EPS for x in delta),
                                    paper=target,passed='' if k=='mse' else int(mean(u)>=target)))
        for auc in ('auc','auc_label'):
            cells=[r for r in out if r['block']==tag and r['metric'] in ('acc',auc,'macro','micro')]
            wins={arm:{(r['dataset'],r['metric']) for r in cells if r['control']==arm
                       and r['benefit']>a.EPS} for arm in CONTROLS}
            print(tag,auc,'paper',sum(r['passed'] for r in cells if r['control']=='previous'),
                  {k:len(v) for k,v in wins.items()},'both',len(wins['global']&wins['local']))
    return out


GROUP_ARMS=('joint','previous','global','local','anchor','pooled')


def grouped_raw(folder):
    data=io.loadmat(a.ROOT/'data/genbase.mat',variable_names=['X','Y'])
    x,y=data['X'],data['Y']
    y=(y.toarray() if sparse.issparse(y) else y).astype(bool)
    fold,groups=grouped.assign(x)
    a.check(len(np.unique(groups))==206 and len(y)==662,'group counts')
    rows,counts=[],[]
    for j in SPLITS:
        v=j%5+1
        ids=[np.flatnonzero(mask) for mask in ((fold!=j)&(fold!=v),fold==v,fold==j)]
        train,val,test=[set(groups[k]) for k in ids]
        a.check(not train&val and not train&test and not val&test,'exact input overlap')
        path=folder/'joint'/f'genbase_grouped_{j}.mat'
        with warnings.catch_warnings():
            if not np.ptp(y[ids[2]].astype(int),axis=0).any():
                warnings.filterwarnings('ignore','Mean of empty slice',RuntimeWarning)
                warnings.filterwarnings('ignore','invalid value encountered in scalar divide',RuntimeWarning)
            part=collect(path,'genbase','grouped',j,ids,x,y,counts)
        for r in part:
            if r['arm'] in GROUP_ARMS:
                rows.append(dict(**r,test_groups=len(test),test_n=len(ids[2])))
    return rows,counts


def grouped_oof(rows,counts,compare=True):
    hist={(int(r['split']),r['arm']):r for r in a.load(a.ROOT/'results/v10/joint_grouped.csv')}
    old={r['arm']:r for r in a.load(a.ROOT/'results/v10/joint_grouped_oof.csv')}
    ix={(int(r['split']),r['arm']):r for r in rows}
    labels={(int(r['split']),r['arm'],int(r['label'])):r for r in counts}
    a.check(len(rows)==len(ix)==30 and len(counts)==len(labels)==810,'grouped records')
    def f1(z):
        tp,actual,predicted=z.T
        return np.mean(2*tp/(actual+predicted).clip(min=1)),2*tp.sum()/max(1,actual.sum()+predicted.sum())
    out=[]
    for arm in GROUP_ARMS:
        data=[ix[j,arm] for j in SPLITS]
        total=np.zeros((27,3),dtype=int)
        original={'previous':'joint','global':'global','local':'local'}.get(arm)
        ratios=[]
        for j,r in enumerate(data,1):
            ref=hist[j,original or 'joint']
            a.check(int(r['test_groups'])==int(ref['test_groups']) and int(r['test_n'])==int(ref['test_n']),
                    'test population')
            a.check(r['block']=='grouped' and r['dataset']=='genbase' and int(r['rep'])==0,'fold')
            a.check(all(t-a.EPS<=float(r[k])<=1 for k,t in zip('ABC',(.75,2/3,.75))),'grouped sparsity')
            a.check(all(0<=float(r[k])<=1 for k in a.KEYS[:4]) and float(r['mse'])>=0,'fold metrics')
            lab=float(r['auc_label'])
            if int(ref['valid_auc_labels']):
                a.check(0<=lab<=1,'label AUC')
                ratios.append(lab)
            else:
                a.check(np.isnan(lab),'undefined label AUC')
            if original and compare:
                for k in KEYS:
                    if k!='auc_label' or int(ref['valid_auc_labels']):
                        a.close(float(r[k]),float(ref[k]),'grouped historical metric')
            z=np.array([[int(labels[j,arm,k][col]) for col in ('tp','actual','predicted')] for k in range(1,28)])
            a.check(np.all(z>=0) and np.all(z[:,0]<=z[:,1:].min(1)) and z.max()<=int(r['test_n'])
                    and z[:,1].sum()==int(ref['positives']),'fold counts')
            a.close(f1(z),(float(r['macro']),float(r['micro'])),'fold F1')
            total+=z
        a.check(sum(int(r['test_n']) for r in data)==662 and len(ratios)==4,'coverage')
        def avg(k):
            return sum(int(r['test_n'])*float(r[k]) for r in data)/662
        macro,micro=f1(total)
        result=dict(arm=arm,rows=662,groups=206,acc=avg('acc'),auc=avg('auc'),macro=macro,micro=micro,
                    mse=avg('mse'),valid_folds=len(ratios),mean_fold_label_auc=mean(ratios))
        if original and compare:
            for k in ('acc','auc','macro','micro','mse'):
                a.close(result[k],float(old[original][k]),'pooled historical control')
        out.append(result)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,default=FOLDER)
    p.add_argument('--summary-only',action='store_true')
    p.add_argument('--other-runtime',action='store_true',
                   help='skip archived Octave score equality for independent raw reruns only')
    args=p.parse_args()
    if args.other_runtime and (args.summary_only or args.directory.resolve()==FOLDER.resolve()):
        p.error('--other-runtime needs separate raw rerun records')
    pilot()
    fit=args.directory/'joint_fits.csv'
    records=a.load(fit) if args.summary_only else raw(args.directory)
    summary=summarize(records,not args.other_runtime)
    if not args.summary_only:
        a.save(fit,records)
    a.save(args.directory/'joint_summary.csv',summary)

    grouped_file=args.directory/'joint_grouped.csv'
    counts_file=args.directory/'joint_grouped_counts.csv'
    rows,counts=(a.load(grouped_file),a.load(counts_file)) if args.summary_only else grouped_raw(args.directory)
    oof=grouped_oof(rows,counts,not args.other_runtime)
    if not args.summary_only:
        a.save(grouped_file,rows)
        a.save(counts_file,counts)
    a.save(args.directory/'joint_grouped_oof.csv',oof)
    print('Genbase grouped OOF',oof[0])
