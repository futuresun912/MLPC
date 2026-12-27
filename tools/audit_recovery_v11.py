"""Audit the four paired V11 sparse readouts and aggregate their CSVs.

The --check option validates archived V10 fits and V11 summaries. A fresh
MATLAB rerun may use a different random stream with --other-runtime.
Use reproduce_recovery_v11 in MATLAB or Octave to regenerate the fits.
"""
import argparse
import csv
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

if __package__:
    from .audit_recovery_v10 import ROOT, PANELS, PENALTIES, check, close, index, read
else:
    from audit_recovery_v10 import ROOT, PANELS, PENALTIES, check, close, index, read

ARCHIVE = list(range(56501, 56516))
FIGURE = list(range(62501, 62521))
NOMINAL = list(range(63501, 63511))
NEW = FIGURE + NOMINAL
BLOCKS = dict(figure=FIGURE, nominal=NOMINAL, new=NEW, archive=ARCHIVE, all=NEW+ARCHIVE)
STAGES = (1, 2, 3, 4)
PUBLIC = ROOT/'results/v11'
EPS = 1e-9


def audit(path, other_runtime):
    data = index(read(path/'recovery_pairs.csv'),
                 product(BLOCKS['all'], PANELS, PENALTIES, STAGES))
    if other_runtime:
        check(path.resolve() != PUBLIC.resolve(), 'published CSV requires archived Octave comparison')
    else:
        records = read(ROOT/'results/v10/recovery_maps.csv')
        old = index([r for r in records if int(r['seed']) in ARCHIVE and r['stage']=='3'],
                    product(ARCHIVE,PANELS,PENALTIES,[3]))
    for key,row in data.items():
        seed,panel,penalty,stage = key
        base = data[seed,panel,penalty,1]
        uniform = seed not in NOMINAL
        check(all(isfinite(v) for k,v in row.items() if k not in ('layout','penalty')),key)
        check(row['layout']==('figure' if uniform else 'nominal') and
              row['shared_mask']==int(uniform) and
              row['true_active']==(1280 if uniform else 1320),key)
        check(0 < row['single_rank_cap'] <= min(39*11,row['full_probe_rank']) and
              row['full_probe_rank']<=row['true_active'],key)
        for k in ('true_active','single_rank_cap','full_probe_rank'):
            check(row[k]==int(row[k])==data[seed,panel,'exclusive',1][k],(key,k))
        check(row['lambda']>0 and .2<=row['min_weight']<=row['max_weight']<=5 and
              0<=row['weighted_end']<=row['weighted_start']*(1+EPS),key)
        for k in ('lambda','min_weight','max_weight','weighted_start','weighted_end',
                  'truth_contrast_power','old_gain','old_readout'):
            check(close(row[k],base[k]),(key,k))
        gain=1 if stage<=2 else .2
        check(close(row['local_gain'],gain) and 0<=row['old_gain']<=1,key)
        for k,lower in zip('ABC',(.75,2/3,.75)):
            name=k+'_within_zero'
            check(lower-EPS<=row[name]<1 and close(row[name],base[name]),(key,name))
        check(0<=row['C_support_f1']<=1 and row['train_rel_rmse']>=0 and
              row['probe_rel_rmse']>=0 and row['permuted_rel_rms']>=0 and
              row['pooled_rel_rmse']>=0 and row['old_readout']>=0,key)
        # B scaling can change the post-hoc optimal assignment, while
        # changing C values alone cannot change either endpoint alignment.
        check(close(row['C_support_f1'],data[seed,panel,penalty,1 if stage<=2 else 3]['C_support_f1']),key)
        u,v = row['contrast_power'],row['truth_contrast_power']
        z,m = row['contrast_cross'],row['pooled_rel_rmse']**2
        check(0<=v<=1+EPS and m+EPS>=v and u>=0 and z*z<=u*v+EPS,key)
        check(close(m+u-2*z,row['probe_rel_rmse']**2) and
              close(m+u,row['permuted_rel_rms']**2),key)
        if stage>2:
            original=data[seed,panel,penalty,stage-2]
            check(close(u,gain**2*original['contrast_power']) and
                  close(z,gain*original['contrast_cross']),key)
        if uniform:
            expected=(307,1280) if panel==1 else (227,680)
            check((row['single_rank_cap'],row['full_probe_rank'])==expected,key)
        if stage==1:
            a=row['old_gain']
            check(close(m+a*a*u-2*a*z,row['old_readout']**2),key)
            if not other_runtime and seed in ARCHIVE:
                ref=old[seed,panel,penalty,3]
                for k in ('probe_rel_rmse','pooled_rel_rmse','permuted_rel_rms'):
                    check(close(row[k],ref[k]),(key,k))
                check(close(row['old_readout'],ref['adjusted_rel_rmse']),key)
    return data


def summarize(data):
    for (block,seeds),panel,penalty in product(BLOCKS.items(),(0,1,2),PENALTIES):
        panels=(panel,) if panel else PANELS
        arms=[[data[s,p,penalty,stage] for s,p in product(seeds,panels)] for stage in STAGES]
        before,weight,shrink,full=arms
        metric='probe_rel_rmse'
        diff=[v[metric]-b[metric] for v,b in zip(full,before)]
        by_seed=[mean(diff[j:j+len(panels)]) for j in range(0,len(diff),len(panels))]
        def avg(rows,k=metric):
            return mean(r[k] for r in rows)
        def wins(rows,k=metric):
            return sum(x[metric]<y[k]-EPS for x,y in zip(full,rows))
        def floor(k):
            return mean(1-r[k]/r['true_active'] for r in full)
        row=dict(block=block,panel=panel,penalty=penalty,pairs=len(full),seeds=len(seeds),
                 raw_v10=avg(before),weighted_only=avg(weight),local_only_change=avg(shrink),
                 raw_v11=avg(full),delta=mean(diff),sd_seed_delta=stdev(by_seed),
                 lower_v10=wins(before),lower_weighted=wins(weight),lower_attenuated=wins(shrink),
                 old_readout=avg(full,'old_readout'),lower_old_readout=wins(full,'old_readout'),
                 pooled=avg(full,'pooled_rel_rmse'),lower_pool=wins(full,'pooled_rel_rmse'),
                 shuffled=avg(full,'permuted_rel_rms'),lower_shuffle=wins(full,'permuted_rel_rms'),
                 training_v10=avg(before,'train_rel_rmse'),training_v11=avg(full,'train_rel_rmse'),
                 aligned_f1_v10=avg(before,'C_support_f1'),aligned_f1_v11=avg(full,'C_support_f1'),
                 mean_single_mse_floor=floor('single_rank_cap'),
                 mean_full_mse_floor=floor('full_probe_rank'))
        if not panel:
            print(block,penalty,len(full),'V10/V11',round(row['raw_v10'],6),round(row['raw_v11'],6),
                  'lower',row['lower_v10'],'vs pool',row['lower_pool'])
        yield row


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,default=PUBLIC)
    p.add_argument('--check',action='store_true')
    p.add_argument('--other-runtime',action='store_true')
    args=p.parse_args()
    result=list(summarize(audit(args.directory,args.other_runtime)))
    summary=args.directory/'recovery_summary.csv'
    if args.check:
        records=read(summary)
        check(len(records)==len(result),'summary length')
        for row,ref in zip(result,records):
            for k,v in row.items():
                check(v==ref[k] if isinstance(v,str) else close(v,float(ref[k])),k)
    else:
        with summary.open('w',newline='') as fp:
            writer=csv.DictWriter(fp,fieldnames=list(result[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(result)
    print('PASS V11 synthetic audit')
