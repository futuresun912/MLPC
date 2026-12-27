"""Validate the paired projection study and aggregate both penalties."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
NEW = list(range(24501, 24511))
OLD = [*range(23501, 23511), *range(1, 6)]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def audit(folder):
    with (folder / 'projection.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    pairs = {}
    for r in rows:
        key = int(r['seed']), int(r['panel']), r['penalty'], int(r['stage'])
        require(key not in pairs and r['layout'] == 'figure', str(key))
        require(int(r['increases']) == 0 and int(r['is_final']) == key[3]-1, str(key))
        require(int(r['iterations']) <= (50 if key[3] == 1 else 1), str(key))
        for metric in ('C_magnitude_auc', 'train_rel_rmse', 'probe_rel_rmse', 'objective_end'):
            require(math.isfinite(float(r[metric])), str(key))
        pairs[key] = r
    require(len(pairs) == 200, 'expected 200 stage records')
    out = []
    for group, seeds in [('new', NEW), ('previous', OLD), ('all', NEW+OLD)]:
        for panel in [0, 1, 2]:
            for penalty in ['exclusive', 'ridge']:
                ids = [(s, p, penalty) for s in seeds for p in ([panel] if panel else [1, 2])]
                a, b = ([pairs[(*i, stage)] for i in ids] for stage in [1, 2])
                for x, y in zip(a, b):
                    for core in 'ABC':
                        for suffix in ['_support_f1', '_within_zero', '_group_zero', '_zero']:
                            require(x[core+suffix] == y[core+suffix], 'changed support')
                for metric in ['C_support_f1', 'C_magnitude_auc', 'probe_rel_rmse', 'train_rel_rmse']:
                    x, y = ([float(r[metric]) for r in side] for side in [a, b])
                    sign = -1 if metric.endswith('rmse') else 1
                    changes = [v-u for u, v in zip(x, y)]
                    out.append(dict(block=group, panel=panel, penalty=penalty, metric=metric,
                                    pairs=len(ids), before=mean(x), after=mean(y),
                                    delta=mean(changes), median_delta=median(changes),
                                    improved=sum(sign*t > 1e-10 for t in changes),
                                    worsened=sum(sign*t < -1e-10 for t in changes)))
    with (folder / 'projection_summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=out[0], lineterminator='\n')
        w.writeheader()
        w.writerows(out)
    print('Verified 100 paired refits and unchanged aligned support statistics.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', type=Path, default=ROOT / 'results/v6')
    audit(parser.parse_args().directory)
