"""Independently check saved single-view predictions. No model fitting or writes.

Run python tools/audit_predictions.py, or add --partial during run_experiments.
Input labels come from data/*.mat. Validation logs allow auditing the reported
argmax and rule application. Raw per-candidate validation predictions and fitted
cores are not saved, so this cannot verify threshold optimality or refit scores.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import io, sparse
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
# Expected linear candidates, nonlinear candidates and iteration budget.
PLAN = {"birds": (6, 3, 100), "emotions": (6, 3, 100), "genbase": (6, 0, 100),
        "medical": (3, 0, 36), "rcv1s2": (1, 0, 8), "yeast": (6, 3, 100)}
TRACKS = ("linear", "extended")
TOL = 1e-10


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, field):
    if not np.allclose(actual, expected, atol=TOL, rtol=0):
        raise ValueError(f"{field} mismatch. Found {actual}, expected {expected}")


def auc_by_row(y, scores):
    # Mann-Whitney U with average ranks for tied scores.
    positives = y.sum(axis=1)
    pairs = positives * (y.shape[1] - positives)
    u = (y * rankdata(scores, axis=1)).sum(axis=1) - positives * (positives + 1) / 2
    valid = pairs > 0
    auc = np.divide(u, pairs, out=np.zeros_like(u), where=valid)
    return auc, valid


def metrics(y, scores, h):
    # Empty unions and undefined example AUC contribute zero in the main means.
    tp = y & h
    union = y | h
    hits = tp.sum(axis=0)
    total = y.sum(axis=0) + h.sum(axis=0)
    ex, ev = auc_by_row(y, scores)
    lab, lv = auc_by_row(y.T, scores.T)
    return {
        "acc": np.mean(tp.sum(axis=1) / union.sum(axis=1).clip(min=1)),
        "auc": ex.mean(),
        "macro": np.mean(2 * hits / total.clip(min=1)),
        "micro": 2 * hits.sum() / max(1, total.sum()),
        "auc_label": lab[lv].mean(), "auc_example_valid": ex[ev].mean(),
        "valid_labels": lv.sum(), "valid_examples": ev.sum(),
        "exact": np.all(y == h, axis=1).mean(),
    }


def validation(path, name):
    log = np.loadtxt(path, delimiter=",", ndmin=2)
    linear, extra, limit = PLAN[name]
    n = linear + extra
    check(log.shape == (n, 16) and np.isfinite(log).all(), "incomplete validation log")
    check(np.array_equal(log[:, 0], np.arange(1, n + 1)), "invalid candidate IDs")
    check(np.array_equal(log[:, 1], [1] * linear + [2] * extra), "invalid feature maps")
    bases = np.r_[np.arange(2, 21), 22, 24, 26] / 40
    check(np.isin(log[:, 7], bases).all() and np.isin(log[:, 8], [0, .2, .4]).all(),
          "threshold outside calibration grid")
    check(((log[:, 9:13] >= 0) & (log[:, 9:13] <= 1)).all(), "validation metric range")
    close(log[:, 13], log[:, 9:13].mean(axis=1), "validation criterion")
    check(np.isin(log[:, 14], np.arange(1, limit + 1)).all(), "validation iteration count")
    # Both searches keep the first winner on exact ties.
    return {track: log[np.argmax(log[:count, 13])]
            for track, count in zip(TRACKS, [linear, n])}


def verify_history(obj, row, limit):
    check(obj.shape == (int(row["iterations"]) + 1,), "incorrect history length")
    check(np.isfinite(obj).all() and (obj >= 0).all(), "invalid objective")
    delta = np.diff(obj)
    check(delta.max() <= TOL, "objective increased")
    close(float(row["max_increase"]), max(0, delta.max()), "max_increase")
    close(float(row["objective_initial"]), obj[0], "objective_initial")
    close(float(row["objective_final"]), obj[-1], "objective_final")
    stop = abs(delta) <= 1e-4 * np.maximum(np.finfo(float).eps, obj[:-1])
    check(not stop[:-1].any(), "continued past stopping criterion")
    check(stop[-1] or len(delta) == limit, "unexplained early stop")
    check(row["status"] == ("relative_change" if stop[-1] else "max_iter"),
          "incorrect termination status")


def audit_track(row, winner, file, x, y, indices):
    mat = io.loadmat(file, squeeze_me=True, struct_as_record=False)
    train, _, test = indices
    for field, idx in zip(("train", "val", "test"), indices):
        check(np.array_equal(mat[field], idx + 1), f"{field} differs from fixed split")
    check(mat["choice"] == winner[0], "saved choice differs from validation winner")
    fields = ["candidate", "map", "r1", "r2", "lambda1", "lambda2", "warm_lambda",
              "base", "exponent", "val_score", "iterations", "fit_s"]
    for key, value in zip(fields, winner[[*range(9), 13, 14, 15]]):
        close(float(row[key]), value, key)

    s, h, local, rule = mat["S"], mat["H"], mat["local_scores"], mat["rule"]
    yt = y[test]
    check(s.shape == h.shape == local.shape == yt.shape, "prediction shape")
    check(np.isfinite(s).all() and np.isfinite(local).all(), "nonfinite prediction")
    prior = y[train].mean(axis=0) + .01
    threshold = winner[7] * (prior / prior.mean()) ** winner[8]
    force = y[train].any(axis=1).all()
    check(rule.atleastone == force and rule.threshold.shape == threshold.shape,
          "decision rule shape or fallback")
    close([rule.base, rule.alpha], winner[7:9], "decision parameters")
    close(rule.threshold, threshold, "training-frequency thresholds")
    decision = s >= rule.threshold
    if force:
        empty = np.flatnonzero(~decision.any(axis=1))
        decision[empty, s[empty].argmax(axis=1)] = True
    check(np.array_equal(h, decision), "decisions differ from thresholded scores")
    scores = metrics(yt, s, decision)
    scores["local_ratio"] = np.sqrt((local**2).sum()) / max(
        np.finfo(float).eps, np.sqrt((s**2).sum()))
    for key, value in scores.items():
        close(float(row[key]), value, key)

    limit = PLAN[row["dataset"]][2]
    verify_history(mat["objective"], row, limit)
    n, labels = len(train), y.shape[1]
    if sparse.issparse(x):
        d = np.count_nonzero(x[train].getnnz(axis=0)) + 1
    elif winner[1] == 2:
        d = min(n, 384) + 1
    else:
        d = np.any(x[train], axis=0).sum() + 1
    r, t = map(int, winner[2:4])
    sizes = (labels * r, (n + 1) * t, d * r * t)
    counts = dict(train_n=n, test_n=len(test), active_d=d, limit=limit,
                  parameters=sum(sizes), full_parameters=labels * d * (n + 1))
    for key, value in counts.items():
        check(int(row[key]) == value, f"incorrect {key}")
    for key, size in zip(("zero_A", "zero_B", "zero_C"), sizes):
        fraction = float(row[key])
        check(0 <= fraction <= 1 and abs(fraction * size - round(fraction * size)) < 1e-6,
              f"{key} incompatible with core size")
    return mat


def audit(directory, partial):
    tags = {f"{name}_{j}" for name in PLAN for j in range(1, 6)}
    ready = {p.stem for p in directory.glob("*.csv") if not p.stem.endswith("_validation")}
    check(ready and ready <= tags, f"no completed splits or unexpected CSV files {ready - tags}")
    if not partial:
        check(ready == tags, f"missing splits {sorted(tags - ready)}")
        expected = {f"{tag}_{track}" for tag in tags for track in TRACKS}
        found = {p.stem for p in (directory / "predictions").glob("*.mat")}
        check(found == expected, f"unexpected or missing prediction files {found ^ expected}")
        logs = {p.stem for p in directory.glob("*_validation.csv")}
        check(logs == {f"{tag}_validation" for tag in tags}, "unexpected or missing logs")

    for name in PLAN:
        splits = [j for j in range(1, 6) if f"{name}_{j}" in ready]
        if not splits:
            continue
        data = io.loadmat(ROOT / "data" / f"{name}.mat")
        x, y = data["X"], data["Y"]
        check(x.shape[0] == len(y) and np.isin(y, [0, 1]).all(), f"invalid {name} data")
        y = y.astype(bool)
        p = np.loadtxt(ROOT / "protocol" / f"{name}.csv", delimiter=",", ndmin=2)
        n = len(y)
        check(p.shape == (n, 5) and (np.sort(p, axis=0) == np.arange(1, n + 1)[:, None]).all(),
              f"invalid {name} protocol")
        check(np.unique(p, axis=1).shape[1] == 5, f"duplicate split in {name}")
        for j in splits:
            tag = f"{name}_{j}"
            idx = np.split(p[:, j-1].astype(int) - 1, [round(.6*n), round(.8*n)])
            with (directory / f"{tag}.csv").open(newline="") as f:
                rows = list(csv.DictReader(f))
            check([r["track"] for r in rows] == list(TRACKS), f"{tag} missing or duplicate tracks")
            winners = validation(directory / f"{tag}_validation.csv", name)
            saved = []
            for row in rows:
                track = row["track"]
                file = directory / "predictions" / f"{tag}_{track}.mat"
                check(row["dataset"] == name and int(row["split"]) == j, f"{tag} metadata")
                try:
                    saved.append(audit_track(row, winners[track], file, x, y, idx))
                except (ValueError, KeyError, AttributeError, IndexError) as exc:
                    raise ValueError(f"{file.name} — {exc}") from exc
            if saved[0]["choice"] == saved[1]["choice"]:
                for key in ("S", "H", "local_scores", "objective"):
                    check(np.array_equal(saved[0][key], saved[1][key]), f"{tag} unequal shared {key}")
    return len(ready)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="audit only completed split CSVs")
    parser.add_argument("--directory", type=Path, default=ROOT / "results" / "main")
    args = parser.parse_args()
    try:
        total = audit(args.directory, args.partial)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(f"Passed {total * 2}/60 prediction rows across {total}/30 splits (absolute tolerance {TOL:g}).")
