"""Audit paired V7 fixed-support projections with the public stage CSVs.

The overlapping seed block must reproduce recovery_new.csv in every printed
field. The second block uses separate new seeds. Panel 0 pools both panels.
"""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean, median, stdev

if __package__:
    from .audit_projection_v6 import require
else:
    from audit_projection_v6 import require

ROOT = Path(__file__).resolve().parents[1]
SHARED = list(range(32901, 32911))
NEW = list(range(34301, 34311))
PENALTIES = ('exclusive', 'ridge')


def indexed(path, seeds, stages):
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    data = {}
    for r in rows:
        key = int(r['seed']), int(r['panel']), r['penalty'], int(r.get('stage', 1))
        require(key not in data and r['layout'] == 'figure', str(key))
        require(int(r['increases']) == 0, str(key))
        if stages == 2:
            require(int(r['is_final']) == key[3]-1, str(key))
        require(1 <= int(r['iterations']) <= (50 if key[3] == 1 else 1), str(key))
        for metric in ('C_magnitude_auc', 'C_support_f1', 'train_rel_rmse', 'probe_rel_rmse',
                       'objective_start', 'objective_end'):
            require(math.isfinite(float(r[metric])) and float(r[metric]) >= 0, str(key))
        require(float(r['objective_end']) <= float(r['objective_start'])*(1+1e-9), str(key))
        data[key] = r
    expected = {(s, p, penalty, stage) for s in seeds for p in (1, 2)
                for penalty in PENALTIES for stage in range(1, stages+1)}
    require(set(data) == expected, f'{path} incomplete design')
    return data


def audit(folder, shared=SHARED, new=NEW):
    rows = indexed(folder/'projection.csv', shared+new, 2)
    overlap = indexed(folder/'recovery_new.csv', shared, 1)
    for key, ref in overlap.items():
        original = {k: v for k, v in rows[key].items() if k not in ('stage', 'is_final')}
        require(original == ref, f'{key} stage 1 differs from recovery_new.csv')
    allowed = {'stage', 'is_final', 'iterations', 'objective_start', 'objective_end',
               'train_rel_rmse', 'probe_rel_rmse', 'C_magnitude_auc'}
    for (s, p, penalty, stage), x in rows.items():
        if stage == 1:
            y = rows[s, p, penalty, 2]
            require(all(x[k] == y[k] for k in x if k not in allowed),
                    f'{s} {p} {penalty} changed endpoints, support or metadata')
    out = []
    for block, seeds in [('shared', shared), ('new', new), ('all', shared+new)]:
        for panel in (0, 1, 2):
            for penalty in PENALTIES:
                ids = [(s, p, penalty) for s in seeds for p in ([panel] if panel else [1, 2])]
                for metric in ('C_support_f1', 'C_magnitude_auc', 'probe_rel_rmse', 'train_rel_rmse'):
                    x, y = ([float(rows[(*i, stage)][metric]) for i in ids] for stage in (1, 2))
                    sign = -1 if metric.endswith('rmse') else 1
                    delta = [v-u for u, v in zip(x, y)]
                    out.append(dict(block=block, panel=panel, penalty=penalty, metric=metric,
                                    pairs=len(ids), before=mean(x), after=mean(y), delta=mean(delta),
                                    paired_sd=stdev(delta), median_delta=median(delta),
                                    improved=sum(sign*t > 1e-10 for t in delta),
                                    worsened=sum(sign*t < -1e-10 for t in delta)))
    with (folder/'projection_summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=out[0], lineterminator='\n')
        w.writeheader()
        w.writerows(out)
    print(f'Verified {len(rows)//2} fixed-support pairs, including {len(overlap)} original fits.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', type=Path, default=ROOT/'results/v7')
    audit(parser.parse_args().directory)
