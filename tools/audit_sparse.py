"""Independently check saved run_sparse_benchmark outputs with NumPy and SciPy.

Use python tools/audit_sparse.py [--directory results/v2] [--protocol protocol] [--partial].
Only completed benchmark CSVs are considered. Auxiliary experiment summaries
are ignored. The audit checks validation and test arithmetic, histories and
reported row occupancies. It cannot verify a fit without the actual cores.
"""
import argparse
import csv
import re
from pathlib import Path

import numpy as np
from scipy import io, sparse

if __package__:
    from .audit_predictions import ROOT, TOL, check, close, metrics
else:
    from audit_predictions import ROOT, TOL, check, close, metrics

DATASETS = ("birds", "emotions", "genbase", "medical", "rcv1s2", "yeast")
PARAMS = "map warm lambda1 lambda2 limit local_scale cold term_weight gamma".split()
METRICS = "acc auc macro micro auc_label auc_example_valid".split()
BASES = np.r_[np.arange(2, 21), 22, 24, 26] / 40
ALPHAS = (0., .2, .4)


def shortlist(name):
    """Independent copy of the fixed candidate grid, including order."""
    if name == "rcv1s2":
        return np.array([[1, 4, .01, .01, 4, .25, 0, 0, 1]])
    if name in ("medical", "genbase"):
        if name == "medical":
            grid = [(.25, .001, .001, 10), (1, .01, .1, 8), (2, .01, .1, 5)]
        else:
            grid = [(.25, .001, .001, 10), (.05, .01, .1, 15), (.25, .1, .1, 20)]
        rows = [[1, *g, .25, cold, 0, 1] for cold in (0, 1) for g in grid]
        if name == "medical":
            rows += [[1, 1, .001, .001, 4, .1, 0, .25, 1],
                     [1, .75, .001, .001, 4, .1, 0, .5, 1],
                     [1, 2, .01, .1, 5, .25, 0, .5, 1]]
    else:
        grid = [(1, 100, .001, .001, 40, .25), (1, 250, .1, 1, 35, .25),
                (1, 500, .01, .1, 20, .2), (1, 100, .01, .1, 25, .1),
                (2, .1, .001, .001, 20, .25), (2, .3, .01, .01, 30, .25)]
        rows = [[*g, 0, 0, 1] for g in grid]
        if name == "yeast":
            rows += [[3, .2, .001, .001, n, scale, 0, 0, gamma]
                     for n, scale, gamma in [(2, .1, 4), (6, .1, 2), (7, .2, 4)]]
    return np.array(rows)


def decide(scores, threshold, force):
    h = scores >= threshold
    if force:
        idx = np.flatnonzero(~h.any(axis=1))
        h[idx, scores[idx].argmax(axis=1)] = True
    return h


def calibration_value(y, h):
    # The two AUCs do not depend on the threshold. Avoid recomputing ranks.
    tp = y & h
    p = tp.sum(axis=0)
    total = y.sum(axis=0) + h.sum(axis=0)
    return (np.mean(tp.sum(axis=1) / (y | h).sum(axis=1).clip(min=1))
            + np.mean(2 * p / total.clip(min=1)) + 2 * p.sum() / max(1, total.sum()))


def novelty(x, train, query):
    counts = np.asarray((x[train] != 0).sum(axis=0)).ravel()
    score = (x[query] != 0) @ (1 / (.5 + counts))
    return (score / (1 + score) / (len(train) + 2))[:, None]


def validation(path, plan, x, y, idx, prior, force):
    mat = io.loadmat(path, squeeze_me=True)
    train, val, test = idx
    for key, expected in zip(("train", "val", "test"), idx):
        check(np.array_equal(mat[key], expected + 1), f"wrong {key} indices")
    check(np.array_equal(np.atleast_2d(mat["plan"]), plan), "candidate shortlist changed")
    log = np.atleast_2d(mat["selection_log"])
    sv = np.atleast_3d(mat["validation_scores"])
    check(log.shape == (len(plan), 9) and np.isfinite(log).all(), "validation log")
    check(sv.shape == (len(val), y.shape[1], len(plan)) and np.isfinite(sv).all(),
          "validation score shape or values")
    target = y[val]
    unseen = ~y[train].any(axis=0)
    quality = []
    for i, (params, row) in enumerate(zip(plan, log)):
        scores = sv[:, :, i]
        base, alpha = row[:2]
        check(base in BASES and alpha in ALPHAS, "threshold outside grid")
        check(row[8] == int(row[8]) and 1 <= row[8] <= params[4], "validation iterations")
        h = decide(scores, base * prior**alpha, force)
        best = max(calibration_value(target, decide(scores, b * prior**a, force))
                   for a in ALPHAS for b in BASES)
        # Multiple grid points can induce identical predictions or tied objectives.
        close(calibration_value(target, h), best, f"candidate {i+1} calibration optimum")
        m = metrics(target, scores, h)
        q = (m["acc"] + m["macro"] + m["micro"] + m["auc"] + 2*m["auc_label"]) / 6
        quality.append(q)
        close(row[2:8], [*(m[key] for key in METRICS[:5]), q], f"candidate {i+1} metrics")
        if params[6]:
            ref = next(j for j, p in enumerate(plan) if p[6] == 0 and
                       np.array_equal(np.delete(p, 6), np.delete(params, 6)))
            close(scores[:, ~unseen], sv[:, ~unseen, ref], "cold-start changed seen labels")
            if unseen.any():
                close(scores[:, unseen], novelty(x, train, val), "validation novelty")
    plain = plan[:, 7] == 0
    masks = {"linear": plain & (plan[:, 0] == 1) & (plan[:, 6] == 0), "sparse": plain}
    if (~plain).any():
        masks["terms"] = ~plain
    winners = {}
    for track, eligible in masks.items():
        # Use logged doubles solely to resolve near-ties in independent arithmetic.
        i = np.argmax(np.where(eligible, log[:, 7], -np.inf))
        close(quality[i], np.max(np.array(quality)[eligible]), f"{track} selection")
        winners[track] = (i, log[i])
    return winners


def verify_support(mat, row, sizes):
    check(np.array_equal(mat["sizes"], sizes), "core dimensions")
    counts = []
    for k, (n, width), divisor in zip("ABC", sizes, (4, 3, 4)):
        occ = mat["occupied_" + k]
        check(occ.shape == (n,) and np.isin(occ, np.arange(width + 1)).all(),
              f"invalid {k} row counts")
        if k == "B":
            check((occ <= width // 3).all(), "sample row support exceeded")
        if k == "C":
            check((occ[:-1] <= 2 * sizes[0][1]).all() and occ[-1] <= width // 4,
                  "feature row or bias support exceeded")
        count, active = int(occ.sum()), np.count_nonzero(occ)
        counts.append(count)
        check(count * divisor <= n * width, f"{k} overall support exceeded")
        check(count * divisor <= active * width, f"{k} active-row support exceeded")
        close(float(row["zero_" + k]), 1 - count / (n * width), f"{k} zero fraction")
        close(float(row["within_" + k]), 1 - count / max(1, active * width), f"{k} active")
        close(float(row["empty_" + k]), 1 - active / n, f"{k} empty")
    check(np.array_equal(mat["counts"], counts), "core counts")
    check(int(row["nnz"]) == sum(counts) and
          int(row["total"]) == sum(n*w for n, w in sizes), "total parameter counts")


def verify_history(obj, row):
    it, cap = int(row["iterations"]), int(row["limit"])
    check(obj.shape == (it+1,) and np.isfinite(obj).all() and (obj >= 0).all(),
          "objective history length or values")
    delta = np.diff(obj)
    check(delta.max() <= TOL, "objective increased")
    close(float(row["max_increase"]), max(0, delta.max()), "maximum increase")
    close([float(row["first"]), float(row["last"])], [obj[0], obj[-1]], "endpoints")
    stop = np.abs(delta) <= 1e-4 * np.maximum(np.finfo(float).eps, obj[:-1])
    check(not stop[:-1].any() and (stop[-1] or it == cap), "unexpected stopping time")


def term_offset(x, weight):
    # Read only the published one-based vocabulary IDs from the fixed schema.
    code = (ROOT / "src" / "mlpc_term_prior.m").read_text(encoding="utf-8")
    groups = re.findall(r"'[A-Z0-9_]+',\s*\[([0-9 ]+)\]", code)
    check(len(groups) == 45, "unrecognized Medical prior table")
    p = np.zeros((x.shape[1], 45))
    for j, group in enumerate(groups):
        p[np.array(group.split(), dtype=int)-1, j] = weight
    norm = np.sqrt(np.asarray(x.multiply(x).sum(axis=1))).clip(min=1e-12)
    return (x @ p) / norm


def verify_prediction(path, row, winner, plan, x, y, idx, prior, force):
    mat = io.loadmat(path, squeeze_me=True, struct_as_record=False)
    i, log = winner
    train, _, test = idx
    yt = y[test]
    check(mat["choice"] == int(row["choice"]) == i+1, "choice differs from validation winner")
    close([float(row[k]) for k in PARAMS], plan[i], "chosen parameters")
    close([float(row[k]) for k in ("base", "alpha", "val_quality", "iterations")],
          log[[0, 1, 7, 8]], "validation provenance")
    for key in ("S", "H", "offset", "local", "global_scores"):
        check(mat[key].shape == yt.shape and np.isfinite(mat[key]).all(), f"invalid {key}")
    scores, rule = mat["S"], mat["rule"]
    close(scores, mat["global_scores"] + mat["local"] + mat["offset"], "score decomposition")
    offset = np.zeros_like(scores)
    mapping, cold, weight = plan[i, [0, 6, 7]]
    if weight:
        offset = term_offset(x[test], weight)
    elif cold:
        unseen = ~y[train].any(axis=0)
        if unseen.any():
            offset[:, unseen] = (novelty(x, train, test) - mat["global_scores"][:, unseen]
                                 - mat["local"][:, unseen])
    elif mapping == 3:
        offset[:] = y[train].mean(axis=0)
    close(mat["offset"], offset, "incorrect offset")
    check(rule.atleastone == force and rule.threshold.shape == prior.shape, "rule shape/fallback")
    close([rule.base, rule.alpha], log[:2], "threshold parameters")
    close(rule.threshold, log[0] * prior**log[1], "threshold values")
    h = decide(scores, rule.threshold, force)
    check(np.array_equal(h, mat["H"]), "test decisions")
    result = metrics(yt, scores, h)
    for key in METRICS:
        close(float(row[key]), result[key], key)
    ratio = np.linalg.norm(mat["local"]) / max(np.finfo(float).eps, np.linalg.norm(scores))
    close(float(row["local_norm_ratio"]), ratio, "local norm ratio")
    if mapping == 3:
        d = len(train)
    elif mapping == 2:
        d = min(384, len(train))
    elif sparse.issparse(x):
        d = np.count_nonzero((x[train] != 0).sum(axis=0))
    else:
        d = x[train].any(axis=0).sum()
    l = yt.shape[1]
    verify_support(mat, row, [(l, l), (len(train)+1, 10), (d+1, l*10)])
    verify_history(mat["objective"], row)
    return mat


def audit(directory, partial, protocol=ROOT / "protocol"):
    store = directory / "predictions"
    splits = predictions = candidates = 0
    expected = set()
    for name in DATASETS:
        csv_path = directory / f"{name}.csv"
        if partial and not csv_path.is_file():
            continue
        with csv_path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        ids = {int(row["split"]) for row in rows}
        check(ids and ids <= set(range(1, 6)) and (partial or len(ids) == 5),
              f"{name} split coverage")
        data = io.loadmat(ROOT / "data" / f"{name}.mat", variable_names=["X", "Y"])
        x, y = data["X"], data["Y"]
        check(x.shape[0] == len(y) and np.isin(y, [0, 1]).all(), f"{name} data")
        y = y.astype(bool)
        n = len(y)
        p = np.loadtxt(protocol / f"{name}.csv", delimiter=",", ndmin=2)
        check(p.shape == (n, 5) and (np.sort(p, axis=0) == np.arange(1, n+1)[:, None]).all()
              and np.unique(p, axis=1).shape[1] == 5, f"{name} overlapping or repeated split")
        plan = shortlist(name)
        for j in sorted(ids):
            tag = f"{name}_{j}"
            idx = np.split(p[:, j-1].astype(int)-1, [round(.6*n), round(.8*n)])
            freq = y[idx[0]].mean(axis=0) + .01
            prior, force = freq / freq.mean(), y[idx[0]].any(axis=1).all()
            group = [row for row in rows if int(row["split"]) == j]
            expected.add(f"{tag}_validation")
            try:
                winners = validation(store / f"{tag}_validation.mat", plan, x, y, idx, prior, force)
                check([r["track"] for r in group] == list(winners), "missing/duplicated tracks")
                saved = {}
                for row in group:
                    track = row["track"]
                    check(row["dataset"] == name, "dataset mismatch")
                    file = store / f"{tag}_{track}.mat"
                    expected.add(file.stem)
                    mat = verify_prediction(file, row, winners[track], plan, x, y, idx, prior, force)
                    if mat["choice"] in saved:
                        other = saved[mat["choice"]]
                        for key in ("S", "H", "offset", "local", "global_scores", "objective",
                                    "occupied_A", "occupied_B", "occupied_C"):
                            check(np.array_equal(mat[key], other[key]), f"shared {key} differs")
                    saved[mat["choice"]] = mat
            except (ValueError, KeyError, AttributeError, IndexError) as exc:
                raise ValueError(f"{tag} — {exc}") from exc
            splits += 1
            candidates += len(plan)
            predictions += len(group)
    check(splits, "no completed dataset CSVs")
    if not partial:
        found = {file.stem for file in store.glob("*.mat")}
        check(expected == found, f"unexpected or missing MAT files {found ^ expected}")
    return splits, candidates, predictions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="audit only completed benchmark CSVs")
    parser.add_argument("--directory", type=Path, default=ROOT / "results" / "v2")
    parser.add_argument("--protocol", type=Path, default=ROOT / "protocol",
                        help="directory with the six one-based split permutation CSVs")
    args = parser.parse_args()
    try:
        ns, nc, npred = audit(args.directory, args.partial, args.protocol)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(f"Passed {ns}/30 splits, {nc} validation candidates, {npred}/65 predictions "
          f"(absolute tolerance {TOL:g}).")
