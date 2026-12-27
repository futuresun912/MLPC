"""Audit V4 against saved raw scores, recompute controls and aggregate results.

Run after run_v4(), with --directory rerun/v4. Pass --summary-only to
regenerate public mean tables from the small reviewed per-fit CSVs.
"""
import argparse
import csv
from pathlib import Path
from statistics import mean, stdev
import numpy as np
from scipy import io, sparse
if __package__:
    from .audit_predictions import ROOT, check, close, metrics, auc_by_row
else:
    from audit_predictions import ROOT, check, close, metrics, auc_by_row

DATA = ('birds', 'emotions', 'genbase', 'medical', 'rcv1s2', 'yeast')
JOBS = DATA + ('genbase_control',)
BLOCKS = ('main', 'extra', 'fresh', 'v4')
KEYS = ('acc', 'auc', 'macro', 'micro', 'auc_label')
EPS = 1e-10


def load(path):
    with path.open() as fp:
        return list(csv.DictReader(fp))


def save(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def decide(score, rule):
    h = score >= rule['threshold']
    if rule['atleastone']:
        i = np.flatnonzero(~h.any(axis=1))
        h[i, score[i].argmax(axis=1)] = True
    return h


def evaluate(y, score, rule):
    check(score.shape == y.shape and np.isfinite(score).all(), 'invalid score matrix')
    return metrics(y, score, decide(score, rule))


def five(m):
    return {k: float(m[k]) for k in KEYS}


def quality(m):
    return (sum(m[k] for k in KEYS[:4]) + 2*m['auc_label'])/6


def audit(path, job, block, j, labels, order):
    z = io.loadmat(path, simplify_cells=True)
    a, b = round(len(labels)*.6), round(len(labels)*.8)
    for k, idx in zip('IJT', np.split(order, [a, b])):
        check(np.array_equal(z[k], idx+1), f'{path.name} {k} split mismatch')
    train, val, test = np.split(labels[order], [a, b])
    score, rule, e = z['S'], z['rule'], z['extra']
    check(rule['atleastone'] == np.all(train.any(axis=1)), 'wrong empty-row rule')
    f = train.mean(axis=0)+.01
    close(rule['threshold'], rule['base']*(f/f.mean())**rule['alpha'], 'decision threshold')
    check(np.array_equal(decide(score, rule), z['H']), 'binary decisions')
    m = evaluate(test, score, rule)
    for k in m:
        close(m[k], z['scores'][k], k)
    obj = np.atleast_1d(z['objective'])
    check(np.isfinite(obj).all() and np.all(np.diff(obj) <= EPS*max(1, obj[0])), 'objective')
    within = []
    for o, w in zip(z['occ'], z['widths']):
        check(np.all((0 <= o) & (o <= w) & (o == np.floor(o))), 'invalid support')
        within.append(1-o.sum()/max(1, np.count_nonzero(o)*w))
    close(within, z['within'], 'support')
    check(np.all(np.array(within) >= np.array([.75, 2/3, .75])-EPS), 'zero budget')
    key = dict(job=job, block=block, split=j)
    row = dict(**key, recipe=z['recipe'], **five(m), **dict(zip(('A','B','C'), within)),
               validation=z['quality'], fit_cpu_s=z['fitTime'], predict_cpu_s=z['predictTime'],
               previous_fit_cpu_s=e.get('oldTime', ''), local_gain=e.get('gain', ''))
    if 'gain' in e:
        val_quality = [quality(evaluate(val, s, rule)) for s in np.moveaxis(e['validation'], 2, 0)]
        close(val_quality, e['log'][:, 2], 'local validation')
        choice = int(e['choice'])-1
        close(val_quality[choice], max(val_quality), 'local selection')
        close(val_quality[choice], z['quality'], 'chosen quality')
        close(e['gain'], e['log'][choice,1], 'gain')
        close(score, e['anchor']['S']+e['adjustment']+e['personal'], 'local decomposition')
        if not e['gain']:
            close(score, e['anchor']['S'], 'zero-gain fallback')
        before = evaluate(test, e['old']['S'], e['old']['rule'])
    elif 'before' in e:
        before = evaluate(test, e['before']['S'], e['before']['rule'])
    else:
        check(job in ('rcv1s2', 'genbase') and e['unchanged'], 'missing control')
        before = m
    row.update({'v3_'+k: float(before[k]) for k in KEYS})
    control, coverage = [], []
    if 'gain' in e:
        # Remove only the individual channels, keeping the shared attenuation.
        controls = {k: evaluate(test, e[k]['S'], e[k]['rule']) for k in ('anchor', 'local')}
        # Numerical cancellation can flip exact score ties. Use direct addition.
        controls['no_personal'] = evaluate(test, e['anchor']['S']+e['adjustment'], rule)
        sh = e['shuffled']
        check(sh.shape == test.shape+(20,), 'expected 20 shuffled predictions')
        summary = [evaluate(test, u, rule) for u in np.moveaxis(sh, 2, 0)]
        controls['shuffled'] = {k: float(np.mean([r[k] for r in summary])) for k in KEYS}
        control = [dict(**key, control=k, **five(v)) for k, v in controls.items()]
    if job in ('medical', 'yeast', 'genbase'):
        y = train.sum(axis=0)
        current, valid = auc_by_row(test.T, score.T)
        previous = e['before']['S'] if 'before' in e else score
        earlier, _ = auc_by_row(test.T, previous.T)
        for tag, active in [('0', y==0), ('1-4', (y>0)&(y<5)), ('5+', y>=5)]:
            ok = active & valid
            coverage.append(dict(**key, positives=tag, valid_labels=ok.sum(), total_valid=valid.sum(),
                                 v3_sum=earlier[ok].sum(), v4_sum=current[ok].sum(),
                                 v4_auc_error=(1-current[ok]).sum()/valid.sum()))
    return row, control, coverage


def feature_groups(x):
    """Exact input identity, excluding labels, hashes and nearest neighbors."""
    if sparse.issparse(x):
        a = x.tocsr(copy=True)
        a.sum_duplicates()
        a.eliminate_zeros()
        a.sort_indices()
        lookup, groups = {}, []
        for start, end in zip(a.indptr, a.indptr[1:]):
            pair = (a.indices[start:end].tobytes(), a.data[start:end].tobytes())
            groups.append(lookup.setdefault(pair,len(lookup)))
        return np.asarray(groups)
    return np.unique(x,axis=0,return_inverse=True)[1].reshape(-1)


def check_overlap(path, ds, block, j, group, labels):
    z=io.loadmat(path, variable_names=['I','T','S','H'],simplify_cells=True)
    i,t=(z[k].astype(int)-1 for k in ('I','T'))
    new=~np.isin(group[t],group[i])
    stats=metrics(labels[t][new],z['S'][new],z['H'][new].astype(bool))
    return dict(dataset=ds,block=block,split=j,rows=len(group),distinct=len(np.unique(group)),
                test=len(t),seen=int(sum(~new)),new=int(sum(new)),**five(stats))


def check_refit(folder):
    """An optional deployment comparison, always separate from the 60% fits."""
    if not (folder/'medical_refit.csv').exists():
        return
    labels = io.loadmat(ROOT/'data'/'medical.mat',variable_names=['Y'])['Y'].astype(bool)
    rows = load(folder/'medical_refit.csv')
    keys = [(r['block'],int(r['split'])) for r in rows]
    check(keys == [(b,j) for b in BLOCKS for j in range(1,6)],'incomplete Medical refits')
    for row,(b,j) in zip(rows,keys):
        base = folder/'predictions'/f'medical_{b}_{j}.mat'
        z = io.loadmat(base, simplify_cells=True)
        u = io.loadmat(base.with_name('refit_'+base.name),simplify_cells=True)
        close(u['D'],np.r_[z['I'],z['J']],'development rows')
        close(u['T'],z['T'],'same holdout')
        close(u['rule']['threshold'],z['rule']['threshold'],'fixed threshold')
        check(np.array_equal(decide(u['S'],z['rule']),u['H']),'refit decisions')
        t=labels[u['T'].astype(int)-1]
        results=evaluate(t,u['S'],z['rule'])
        for k in KEYS:
            close(results[k],float(row[k]),'refit '+k)
        for a,key in [('I','60'),('D','80')]:
            idx=(z if a=='I' else u)[a].astype(int)-1
            cold=~labels[idx].any(axis=0)
            check(int(row['valid_unseen'+key])==sum(cold & t.any(axis=0) & ~t.all(axis=0)), 'cold count')
        for o,w,k in zip(u['occ'],u['w'],'ABC'):
            close(1-o.sum()/max(1,np.count_nonzero(o)*w),float(row['within_'+k]),'refit zeros')
    print('Separate Medical 80% refits verified',len(rows))


def collect(folder):
    rows, control, coverage, overlap = [], [], [], []
    for job in JOBS:
        ds = job.split('_')[0]
        data = io.loadmat(ROOT/'data'/f'{ds}.mat', variable_names=['X','Y'])
        labels = data['Y'].astype(bool)
        group = feature_groups(data['X'])
        for block in BLOCKS:
            protocol = ROOT/'protocol'/('' if block == 'main' else block)
            P = np.loadtxt(protocol/f'{ds}.csv', delimiter=',', dtype=int)-1
            check(P.shape == (len(labels),5) and np.all(np.sort(P,axis=0)==np.arange(len(labels))[:,None]),
                  'non-permutation')
            for j, order in enumerate(P.T,1):
                if block=='v4':
                    check(np.array_equal(order, np.random.default_rng(61000+j).permutation(len(labels))),
                          'V4 seed mismatch')
                row, con, cov = audit(folder/'predictions'/f'{job}_{block}_{j}.mat', job, block, j, labels, order)
                rows.append(row)
                if job in DATA:
                    path = folder/'predictions'/f'{job}_{block}_{j}.mat'
                    overlap.append(check_overlap(path,ds,block,j,group,labels))
                control.extend(con)
                coverage.extend(cov)
        print(job, 'verified', flush=True)
    save(folder/'fits.csv',rows)
    save(folder/'controls.csv',control)
    save(folder/'coverage.csv',coverage)
    save(folder/'overlap.csv',overlap)


def summarize(folder):
    data = load(folder/'fits.csv')
    controls = load(folder/'controls.csv')
    rows = {(r['job'],r['block'],int(r['split'])):r for r in data}
    check(len(rows)==len(data)==140,'expected 120 benchmark and 20 diagnostic fits')
    ctr = {(r['job'],r['block'],int(r['split']),r['control']):r for r in controls}
    check(len(ctr)==len(controls)==240,'missing controls')
    refs = {r['dataset']:r for r in load(ROOT/'protocol'/'table_iii.csv')}
    old = {(r['dataset'],r['block'],r['metric']):r for r in load(ROOT/'results/v3/summary.csv')}
    scores, comp = [], []
    for block in (*BLOCKS,'previous15','all20'):
        blocks = BLOCKS if block=='all20' else BLOCKS[:3] if block=='previous15' else (block,)
        for job in JOBS:
            ds = job.split('_')[0]
            keys = [(job,b,j) for b in blocks for j in range(1,6)]
            for k in KEYS:
                v = [float(rows[i][k]) for i in keys]
                prev = [float(rows[i]['v3_'+k]) for i in keys]
                if job in DATA:
                    if block in BLOCKS[:3]:
                        close(prev,[float(old[job,block,k][f'split_{j}']) for j in range(1,6)],'V3 archive '+job+block+k)
                    paper = float(refs[ds]['auc' if k=='auc_label' else k])
                    scores.append(dict(block=block,dataset=ds,metric=k,splits=len(v),paper=paper,
                                       mean=mean(v),sd=stdev(v),v3=mean(prev),delta_v3=mean(v)-mean(prev),
                                       delta_paper=mean(v)-paper,passed=int(mean(v)>=paper),
                                       splits_passed=sum(x>=paper for x in v)))
                if job not in ('birds','emotions','genbase_control'):
                    continue
                for control in ('anchor','local','no_personal','shuffled'):
                    c=[float(ctr[(*i,control)][k]) for i in keys]
                    delta=[x-y for x,y in zip(v,c)]
                    comp.append(dict(block=block,dataset=ds,metric=k,control=control,mean=mean(v),
                                     reference=mean(c),delta=mean(delta),sd=stdev(delta),
                                     wins=sum(d>EPS for d in delta),ties=sum(abs(d)<=EPS for d in delta),
                                     losses=sum(d< -EPS for d in delta),v3_delta=mean(prev)-mean(c)))
        for auc in ('auc','auc_label'):
            sub=[r for r in scores if r['block']==block and r['metric'] in ('acc',auc,'macro','micro')]
            check(len(sub)==24,'incomplete comparisons')
            print(block,auc,sum(r['passed'] for r in sub),'/24',
                  [(r['dataset'],r['metric'],round(r['mean'],5)) for r in sub if not r['passed']])
    save(folder/'summary.csv',scores)
    save(folder/'comparisons.csv',comp)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--directory',type=Path,default=ROOT/'results/v4')
    parser.add_argument('--summary-only',action='store_true')
    args=parser.parse_args()
    if not args.summary_only:
        collect(args.directory)
        check_refit(args.directory)
    summarize(args.directory)
