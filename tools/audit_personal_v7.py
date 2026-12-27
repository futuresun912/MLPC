"""Check and aggregate the six matched V7 personalization studies.

Descriptive statistics only. Repeated holdouts can overlap. First average
the 20 randomized score metrics within a split, then form five differences.
Input data are the small per-split CSVs written by run_personal_v7.
In the activity table, rates use the held-out sample count as denominator.
Better/worse describes the joint model relative to the named arm in example
Jaccard. The other arm can change labels without changing example Jaccard.
"""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
# n, label count, warm-start ridge, lambda1, lambda2, sweep cap
PLAN = {
    'birds': (645, 19, 100, .001, .001, 40),
    'emotions': (593, 6, 100, .001, .001, 40),
    'genbase': (662, 27, .25, .001, .001, 10),
    'medical': (978, 45, .25, .001, .001, 10),
    'rcv1s2': (6000, 101, 4, .01, .01, 4),
    'yeast': (2417, 14, 100, .001, .001, 40),
}
METRICS = ('acc', 'auc', 'macro', 'micro', 'auc_label')
ARMS = ('joint', 'global', 'local', 'drop', 'pool', 'random')
PAIRS = [('joint', k) for k in ARMS[1:]]+[('local', 'global')]
EPS = 1e-10


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def parse(folder, name, block):
    with (folder / f'personal_{name}.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    return validate(rows, name, block)


def validate(rows, name, block):
    n, labels, warm, one, two, cap = PLAN[name]
    fits = {}
    for row in rows:
        arm = row.pop('arm')
        check(row.pop('dataset') == name and row.pop('block') == block, name)
        r = {k: float(v) for k, v in row.items()}
        key = r['split'], arm, r['rep']
        error = f'{name} {key}'
        check(key not in fits and all(map(math.isfinite, r.values())), error)
        fits[key] = r
        check(r['r1'] == labels and r['r2'] == 10 and r['seed'] == 16+r['split'], error)
        check(r['warm'] == warm and r['lambda1'] == one and r['lambda2'] == two, error)
        check(r['local_scale'] == .25 and r['cap'] == cap and 1 <= r['iterations'] <= cap, error)
        check(r['objective_start'] + EPS >= r['objective_end'] >= 0, error)
        check(r['within_A'] >= .75-EPS and r['within_B'] >= 2/3-EPS and r['within_C'] >= .75-EPS, error)
        check(r['alpha'] in (0, .2, .4) and r['base']*40 in [*range(2, 21), 22, 24, 26], error)
        check(0 <= r['val_quality'] <= 1 and 0 <= r['map_variation'] <= 1+EPS, error)
        check(all(0 <= r[m] <= 1 for m in METRICS), error)
        check(r['test_n'] == n-round(.8*n), error)
        counts = [r[k] for k in ('better_queries', 'worse_queries', 'changed_queries')]
        check(all(x >= 0 and x.is_integer() for x in counts), error)
        check(sum(counts[:2]) <= counts[2] <= r['test_n'], error)
        if arm == 'global':
            check(r['map_variation'] == r['local_ratio'] == 0, error)
        if arm == 'joint':
            check(counts == [0]*3, error)
    required = {(j, arm, b) for j in range(1, 6) for arm in ARMS
                for b in (range(1, 21) if arm == 'random' else [0])}
    check(fits.keys() == required, name+' incomplete design')
    for (j, arm, _), r in fits.items():
        joint = fits[j, 'joint', 0]
        gap = (joint['acc']-r['acc'])*r['test_n']
        check(-r['worse_queries']-EPS <= gap <= r['better_queries']+EPS, name+' Jaccard counts')
        if arm in ('drop', 'pool', 'random'):
            metrics = (*METRICS, 'rep', 'better_queries', 'worse_queries', 'changed_queries')
            check(all(r[k] == joint[k] for k in r if k not in metrics), name+' frozen joint metadata')
    return fits


def aggregate(folder, block):
    paired, activity = [], []
    for name in PLAN:
        fits = parse(folder, name, block)

        def values(arm, field):
            return [mean(fits[j, arm, i][field] for i in (range(1, 21) if arm == 'random' else [0]))
                    for j in range(1, 6)]

        for arm in ARMS:
            n = fits[1, 'joint', 0]['test_n']
            item = dict(dataset=name, block=block, arm=arm, pairs=5,
                        changed_rate=mean(values(arm, 'changed_queries'))/n,
                        joint_better_rate=mean(values(arm, 'better_queries'))/n,
                        joint_worse_rate=mean(values(arm, 'worse_queries'))/n)
            if arm in ('joint', 'global', 'local'):
                item.update(map_variation=mean(values(arm, 'map_variation')),
                            local_ratio=mean(values(arm, 'local_ratio')))
            activity.append(item)
        for model, control in PAIRS:
            for metric in METRICS:
                a, b = values(model, metric), values(control, metric)
                changes = [x-y for x, y in zip(a, b)]
                paired.append(dict(dataset=name, block=block, model=model, control=control, metric=metric,
                                   pairs=len(a), score=mean(a), reference=mean(b), delta=mean(changes),
                                   paired_sd=stdev(changes), wins=sum(x > EPS for x in changes),
                                   ties=sum(abs(x) <= EPS for x in changes), losses=sum(x < -EPS for x in changes)))
    for suffix, records in [('summary', paired), ('activity', activity)]:
        with (folder/f'personal_{suffix}.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=records[0], lineterminator='\n')
            w.writeheader()
            w.writerows(records)
    count = len(PLAN)*5
    print(f'Checked {3*count} matched fits, {2*count} fixed interventions and {20*count} permutations.')
    for model, control in PAIRS:
        for names in (list(PLAN)[:3], list(PLAN)):
            scores = [r['delta'] for r in paired if r['model'] == model and r['control'] == control
                      and r['metric'] != 'auc_label' and r['dataset'] in names]
            print(model, control, 'datasets', len(names), 'example AUC convention',
                  'wins', sum(d > EPS for d in scores), 'ties', sum(abs(d) <= EPS for d in scores),
                  'losses', sum(d < -EPS for d in scores))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', type=Path, default=ROOT/'results/v7')
    parser.add_argument('--block', default='v7')
    args = parser.parse_args()
    aggregate(args.directory, args.block)
