"""Recompute V10 summaries in isolation or rebuild them from --raw DIR.

Use --verify with --raw only for the distributed records. New fits can
differ in timings, initial random streams and floating point operations.
"""
import argparse
import csv
import math
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent/'results/v10'
TABLES = ('summary', 'variants', 'linear_summary', 'joint_summary',
          'joint_grouped_summary', 'joint_grouped_oof', 'extensions_summary',
          'penalty_summary', 'recovery_summary')


def equal(x, y):
    if x == y:
        return True
    try:
        return math.isclose(float(x),float(y),rel_tol=1e-10,abs_tol=1e-12)
    except ValueError:
        return False


def verify(folder):
    for table in TABLES:
        name=table+'.csv'
        with (PUBLIC/name).open() as ref,(folder/name).open() as new:
            a,b=list(csv.reader(ref)),list(csv.reader(new))
        if len(a)!=len(b) or not a:
            raise ValueError(f'{name} size')
        for i,(x,y) in enumerate(zip(a,b),1):
            if len(x)!=len(y) or any(not equal(v,w) for v,w in zip(x,y)):
                raise ValueError(f'{name} row {i}')


def timings():
    rows=[]
    for name in ('multiview_speed_first.csv','multiview_speed.csv'):
        with (PUBLIC/name).open() as f:
            rows.extend(csv.DictReader(f))
        if len(rows)%4:
            raise ValueError('timing panel')
    if len(rows)!=8:
        raise ValueError('timing coverage')
    for i,r in enumerate(rows,1):
        if (int(r['round'])!=(i-1)%4+1 or int(r['fast_first'])!=i%2 or int(r['steps'])!=16
                or not all(0<=float(r[k])<1e-9 for k in ('score_error','objective_error'))):
            raise ValueError('timing or numerical agreement')
    for s in ('train','predict'):
        ratios=[]
        for r in rows:
            old,new=float(r[s+'_old']),float(r[s+'_new'])
            if not (old>0 and new>0 and math.isclose(old/new,float(r[s+'_ratio']),rel_tol=1e-8)):
                raise ValueError('timing ratio')
            ratios.append(old/new)
        print('Multiview',s,'median CPU ratio',round(median(ratios),4))


def run(folder,raw,other=False):
    for study in ('holdout_v8','linear_v9','extensions_v10','joint_v10',
                  'grouped_joint_v10','penalty_v10','recovery_v10'):
        options=['--block','v10'] if study in ('holdout_v8','linear_v9') else []
        if study=='recovery_v10':
            if other:
                options.append('--other-runtime')
        elif not raw:
            options.append('--summary-only')
        subprocess.run([sys.executable,str(HERE/f'audit_{study}.py'),'--directory',
                        str(folder),*options],check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,metavar='DIR')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--verify',action='store_true',help='compare rebuilt summaries with published CSVs')
    mode.add_argument('--other-runtime',action='store_true',help='allow a new RNG in synthetic experiments')
    args=p.parse_args()
    if not args.raw and (args.verify or args.other_runtime):
        p.error('these options require --raw DIR')
    # Keep bundled evidence read-only. For explicit reruns use the supplied
    # working directory, preserving the published CSVs as an independent check.
    with TemporaryDirectory() as tmp:
        target=Path(tmp)
        if not args.raw:
            for file in PUBLIC.glob('*.csv'):
                if file.stem not in TABLES:
                    shutil.copyfile(file,target/file.name)
        elif args.raw.resolve()==PUBLIC.resolve() or args.verify:
            if args.other_runtime:
                p.error('use a separate run directory for --other-runtime')
            for name in ('predictions','variants','linear','joint','joint_groups',
                         'multiview','yeast','development','penalty'):
                shutil.copytree(args.raw/name,target/name)
            for name in ('penalty_support','recovery_archive','recovery_fresh',
                         'recovery_nominal','recovery_confirm','recovery_maps'):
                shutil.copyfile(args.raw/(name+'.csv'),target/(name+'.csv'))
        else:
            target=args.raw
        run(target,bool(args.raw),args.other_runtime)
        if not args.raw or args.verify or args.raw.resolve()==PUBLIC.resolve():
            verify(target)
            timings()
    print('PASS V10 audit')
