"""Pair the fixed .35 transfer models with their independently fitted controls.

run_personal_v8 writes one file per dataset and block. The public export
combines them with the block and all 20 permutation indices preserved.
The transfer weight is fixed by the driver, not estimated from the records.
"""
import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

if __package__:
    from . import audit_personal_v7 as base
else:
    import audit_personal_v7 as base

ROOT, EPS = base.ROOT, base.EPS
BLOCKS = ('v7', 'v8')
SPLITS = range(1, 6)
DATA = tuple(base.PLAN)


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def score(fit, arm, metric, j):
    ids = range(1, 21) if arm == 'random' else (0,)
    return mean(fit[j, arm, i][metric] for i in ids)


def describe(x, y):
    d = [a-b for a, b in zip(x, y)]
    return dict(splits=len(d), model_mean=mean(x), control_mean=mean(y), delta=mean(d),
                paired_sd=stdev(d), wins=sum(z > EPS for z in d), ties=sum(abs(z) <= EPS for z in d),
                losses=sum(z < -EPS for z in d))


def aggregate(folder, summary_only=False):
    if summary_only:
        records = read(folder/'personal.csv')
    else:
        records = [r for b in BLOCKS for ds in DATA
                   for r in read(folder/'personal'/b/f'personal_{ds}.csv')]
    base.check(len(records) == 1500, 'expected 60 matched sets of 25 records')
    fits, past = {}, {}
    for ds in DATA:
        past[ds] = base.parse(ROOT/'results/v7', ds, 'v7')
        for block in BLOCKS:
            rows = [r.copy() for r in records if (r['dataset'], r['block']) == (ds, block)]
            x = fits[ds, block] = base.validate(rows, ds, block)
            if block == 'v7':
                for j in SPLITS:
                    g = j, 'global', 0
                    # The unchanged global model must reproduce every V7 metric.
                    for field in (*base.METRICS, 'objective_start', 'objective_end', 'val_quality'):
                        v = past[ds][g][field]
                        base.check(abs(x[g][field]-v) <= 1e-8*max(1, abs(v)), f'{ds} {j} {field}')
    if not summary_only:
        save(folder/'personal.csv', records)
    reference = read(folder/'baseline.csv')
    base.check(len(reference) == 30, 'expected 30 zero-transfer controls')
    fresh = {}
    for row in reference:
        key = row['dataset'], int(row['split'])
        base.check(key not in fresh and row['block'] == 'v8' and float(row['transfer']) == 0,
                   'invalid zero-transfer control')
        fresh[key] = {k: float(row[k]) for k in base.METRICS}
        base.check(all(0 <= v <= 1 for v in fresh[key].values()), 'invalid baseline metric')
    summary = []
    for group in ('v7', 'v8', 'all10'):
        blocks = BLOCKS if group == 'all10' else (group,)
        scores = {}
        for ds in DATA:
            for metric in base.METRICS:
                arms = {arm: [score(fits[ds, b], arm, metric, j) for b in blocks for j in SPLITS]
                        for arm in base.ARMS}
                arms['previous_joint'] = [score(past[ds], 'joint', metric, j) if b == 'v7'
                                          else fresh[ds, j][metric] for b in blocks for j in SPLITS]
                scores[ds, metric] = {key: mean(v) for key, v in arms.items()}
                for arm, values in arms.items():
                    if arm == 'joint':
                        continue
                    summary.append(dict(block=group, dataset=ds, metric=metric, control=arm,
                                        **describe(arms['joint'], values)))
        for auc in ('auc', 'auc_label'):
            for names in (DATA[:3], DATA):
                sets = [scores[ds, m] for ds in names for m in ('acc', auc, 'macro', 'micro')]
                counts = {arm: sum(z['joint'] > z[arm]+EPS for z in sets)
                          for arm in sets[0] if arm != 'joint'}
                both = sum(z['joint'] > max(z['global'], z['local'])+EPS for z in sets)
                print(group, auc, len(names), 'datasets, joint strictly beats both', both, '/', len(sets), counts)
    save(folder/'personal_summary.csv', summary)
    print('Verified 180 fits, 120 fixed interventions and 1200 randomized assignments.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=ROOT/'results/v8')
    parser.add_argument('--summary-only', action='store_true')
    args = parser.parse_args()
    aggregate(args.directory, args.summary_only)
