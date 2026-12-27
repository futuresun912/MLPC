"""Rebuild public MLPC summaries in isolation or audit raw V11 records."""
import argparse
import csv
from itertools import product
import math
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent/'results/v11'
TABLES=('summary','variants','linear_summary','development_summary','joint_summary',
        'joint_grouped_oof','penalty_summary','recovery_summary')
RAW=('predictions','variants','development','linear','joint','penalty')


def same(x,y):
    if x==y:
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
        if not a or len(a)!=len(b):
            raise ValueError(f'{table} length')
        for i,(x,y) in enumerate(zip(a,b),1):
            if len(x)!=len(y) or any(not same(v,w) for v,w in zip(x,y)):
                raise ValueError(f'{table} row {i}')


def timings(folder):
    profiles={'calibration':dict(birds=[129],emotions=[118],genbase=[133],medical=[195],
                                 yeast=[484],rcv1s2=[1200]),
              'sparse':dict(genbase=[1,32,132],medical=[1,32,196],rcv1s2=[1,32,1200])}
    for study,sets in profiles.items():
        f=folder/(study+'_speed.csv')
        with f.open() as stream:
            rows=list(csv.DictReader(stream))
        indexed={(r['dataset'],int(r['rows']),int(r['round'])):r for r in rows}
        keys={(ds,n,j) for ds,counts in sets.items() for n,j in product(counts,range(1,7))}
        if set(indexed)!=keys or len(keys)!=len(rows):
            raise ValueError(f'{study} timing coverage')
        for ds,counts in sets.items():
            for n in counts:
                ratios=[]
                for j in range(1,7):
                    r=indexed[ds,n,j]
                    x,y=float(r['old_cpu']),float(r['new_cpu'])
                    if not (0<x<math.inf and 0<y<math.inf and int(r['fast_first'])==j%2 and
                            math.isclose(x/y,float(r['ratio']),rel_tol=1e-8) and int(r['changed'])==0):
                        raise ValueError(f'{study} timing or decisions')
                    if study=='sparse' and not (0<=float(r['error'])<1e-9 and int(r['neighbor_changes'])==0):
                        raise ValueError(f'{study} parity')
                    ratios.append(x/y)
                print(study,ds,n,'median ratio',round(median(ratios),4))


def run(folder,raw,other):
    for study in ('holdout_v8','linear_v9','refit_v11','joint_v11','penalty_v11','recovery_v11'):
        options=['--block','v11'] if study in ('holdout_v8','linear_v9') else []
        if study!='recovery_v11' and not raw:
            options.append('--summary-only')
        if study in ('joint_v11','recovery_v11') and other:
            options.append('--other-runtime')
        subprocess.run([sys.executable,str(HERE/f'audit_{study}.py'),'--directory',
                        str(folder),*options],check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,metavar='DIR')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--verify',action='store_true',help='verify the distributed raw records in isolation')
    mode.add_argument('--other-runtime',action='store_true',help='allow a fresh RNG for independent reruns')
    args=p.parse_args()
    if not args.raw and (args.verify or args.other_runtime):
        p.error('these options require --raw DIR')
    published=args.raw and args.raw.resolve()==PUBLIC.resolve()
    if published and args.other_runtime:
        p.error('choose a separate output directory for new runs')
    with TemporaryDirectory() as tmp:
        dest=Path(tmp)
        if not args.raw:
            for f in PUBLIC.glob('*.csv'):
                if f.stem not in TABLES:
                    shutil.copyfile(f,dest/f.name)
        elif published or args.verify:
            for d in RAW:
                shutil.copytree(args.raw/d,dest/d)
            for name in ('recovery_pairs.csv','penalty_stress.csv'):
                shutil.copyfile(args.raw/name,dest/name)
        else:
            dest=args.raw
        run(dest,bool(args.raw),args.other_runtime)
        if not args.raw or args.verify or published:
            verify(dest)
            timings(PUBLIC)
    print('PASS V11 audit')
