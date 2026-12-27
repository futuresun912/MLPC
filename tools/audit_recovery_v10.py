"""Check V10 synthetic paired stages, map diagnostics and V9 references.

Run after reproduce_recovery_v10 or on the published CSVs. This checks
internal identities and aggregate statistics. Full numerical reproduction
of the coefficient maps requires running the MATLAB/Octave experiment.
"""
import argparse
import csv
from itertools import product
from math import isclose, isfinite, isnan, sqrt
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = dict(fresh=list(range(53401, 53416)), nominal=list(range(54401, 54411)),
              archive=[*range(38401, 38416), *range(45501, 45516)],
              confirm=list(range(56501, 56516)))
PANELS = (1, 2)
PENALTIES = ('exclusive', 'ridge')
STAGES = (1, 2, 3)
EPS = 1e-9


def check(ok, label):
    if not ok:
        raise ValueError(label)


def close(x, y):
    return isclose(x, y, rel_tol=EPS, abs_tol=EPS) or (isnan(x) and isnan(y))


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def index(records, expected):
    data = {}
    for row in records:
        key = int(row['seed']), int(row['panel']), row['penalty'], int(row.get('stage', 1))
        check(key not in data, ('duplicate', key))
        data[key] = {k: (v if k in ('layout', 'penalty') else float(v))
                     for k, v in row.items()}
    check(set(data) == set(expected), 'missing or extra simulation keys')
    return data


def audit(path, other_runtime=False):
    seeds = [s for block in BLOCKS.values() for s in block]
    maps = index(read(path/'recovery_maps.csv'), product(seeds, PANELS, PENALTIES, STAGES))
    records = {}
    for block, group in BLOCKS.items():
        data = index(read(path/f'recovery_{block}.csv'),
                     product(group, PANELS, PENALTIES, STAGES))
        records.update(data)
        for (s, p, name, stage), row in data.items():
            key = s, p, name, stage
            ref, diag = data[s,p,name,1], maps[key]
            check(row['layout'] == diag['layout'] ==
                  ('nominal' if block == 'nominal' else 'figure'), key)
            check(row['is_final'] == (stage == 3) and row['increases'] == 0, key)
            check(row['lambda'] == (1e-3 if p == 1 else 1e-8) and
                  row['p'] == row['q'] == (1 if p == 2 and name == 'exclusive' else 2), key)
            check(1 <= row['iterations'] <= (50 if stage == 1 else 1), key)
            check(0 <= row['objective_end'] <= row['objective_start']*(1+EPS), key)
            for k, v in row.items():
                if k.startswith(('A_', 'B_', 'C_')) and k != 'C_magnitude_auc':
                    check(close(ref[k], v), (key, k))
            for k, bound in zip('ABC', (.75, 2/3, .75)):
                check(row[k+'_within_zero'] >= bound-EPS, key)
            for k in ('probe_rel_rmse', 'train_rel_rmse', 'C_magnitude_auc'):
                check(isfinite(row[k]) and row[k] >= 0, key)
            u, v = diag['contrast_power'], diag['truth_contrast_power']
            z, m = diag['contrast_cross'], diag['pooled_rel_rmse']**2
            check(0 <= v <= 1+EPS and u >= 0 and z*z <= u*v+EPS and m+EPS >= v, key)
            check(close(row['probe_rel_rmse'], diag['probe_rel_rmse']) and
                  close(m+u, diag['permuted_rel_rms']**2) and
                  close(m+u-2*z, row['probe_rel_rmse']**2), key)
            gain = diag['contrast_gain']
            check(0 <= gain <= 1 and close(m+gain**2*u-2*gain*z,
                                          diag['adjusted_rel_rmse']**2), key)
            check(close(gain, maps[s,p,name,1]['contrast_gain']), key)
            # Match the permutation reference to the actual prediction
            # rule, including any shrinkage of individual contrasts.
            diag['adjusted_permuted_rel_rms'] = sqrt(m + gain**2 * u)
            row.update(diag)
    if other_runtime:
        check(path.resolve() != (ROOT/'results/v10').resolve(),
              'Published results require matching the historical V9 fits')
        print('Different runtime. Skipping historical V9 numerical equality only.')
        return records
    archives = [r for f in ('figure','new')
                for r in read(ROOT/'results/v9'/f'recovery_{f}.csv')
                if int(r['seed']) in BLOCKS['archive']]
    old = index(archives, product(BLOCKS['archive'], PANELS, PENALTIES, [1]))
    for key, past in old.items():
        for k, value in past.items():
            actual = records[key][k]
            check(value == actual if isinstance(value,str) else close(value,actual), (key,k))
    return records


def aggregate(records):
    result = []
    for block, seeds in [*BLOCKS.items(), ('new', BLOCKS['fresh']+BLOCKS['nominal']),
                         ('prior110', BLOCKS['fresh']+BLOCKS['nominal']+BLOCKS['archive']),
                         ('all', sum(BLOCKS.values(), []))]:
        for name, panel in product(PENALTIES, (0, 1, 2)):
            panels = (panel,) if panel else PANELS
            fits = [[records[s,p,name,i] for s in seeds for p in panels] for i in STAGES]
            for k in ('probe_rel_rmse','train_rel_rmse','C_support_f1','C_magnitude_auc',
                      'A_support_f1','B_support_f1','pooled_rel_rmse','permuted_rel_rms',
                      'contrast_power','contrast_cross','contrast_gain','adjusted_rel_rmse'):
                a, b, c = ([r[k] for r in f] for f in fits)
                diff = [x-y for x,y in zip(c,a)]
                sd = stdev(mean(diff[i:i+len(panels)]) for i in range(0,len(diff),len(panels)))
                r = dict(block=block, panel=panel, penalty=name, metric=k, pairs=len(a),
                         seeds=len(seeds), v9=mean(a), isotropic=mean(b), v10=mean(c),
                         v10_minus_v9=mean(diff), sd_seed_delta=sd,
                         lower_than_v9=sum(t < -EPS for t in diff),
                         higher_than_v9=sum(t > EPS for t in diff),
                         lower_than_isotropic=sum(x < y-EPS for x,y in zip(c,b)),
                         higher_than_isotropic=sum(x > y+EPS for x,y in zip(c,b)))
                if k in ('probe_rel_rmse','adjusted_rel_rmse'):
                    d = [row[k]-row['pooled_rel_rmse'] for row in fits[-1]]
                    r['v10_minus_pool'] = mean(d)
                    r['lower_than_pool'] = sum(t < -EPS for t in d)
                    perm = ('adjusted_permuted_rel_rms' if k == 'adjusted_rel_rmse'
                            else 'permuted_rel_rms')
                    r['lower_than_permuted'] = sum(row[k] < row[perm]-EPS for row in fits[-1])
                    r['lower_than_unit'] = sum(x < 1-EPS for x in c)
                else:
                    for field in ('v10_minus_pool','lower_than_pool','lower_than_permuted',
                                  'lower_than_unit'):
                        r[field] = ''
                result.append(r)
                if k=='probe_rel_rmse' and not panel:
                    print(block,name,len(c),*[f'{mean(x):.6f}' for x in (a,b,c)],
                          'lower vs V9 / isotropic',r['lower_than_v9'],r['lower_than_isotropic'])
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,default=ROOT/'results/v10')
    p.add_argument('--check',action='store_true',help='compare saved summary without writing')
    p.add_argument('--other-runtime', action='store_true',
                   help='for a separate rerun with different MATLAB/Octave RNG or BLAS, '
                        'skip numerical equality to the committed Octave V9 fits')
    args = p.parse_args()
    out = aggregate(audit(args.directory, args.other_runtime))
    summary = args.directory/'recovery_summary.csv'
    if args.check:
        saved = read(summary)
        check(len(saved)==len(out), 'summary length')
        for r,t in zip(out,saved):
            for k,v in r.items():
                check(v==t[k] if isinstance(v,str) else close(v,float(t[k])), (k,t))
    else:
        with summary.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(out)
    print('PASS V10 recovery audit')
