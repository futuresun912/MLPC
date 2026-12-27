"""Verify rank-v3 validation, held-out scores, support and train-count breakdown.

Run python tools/audit_rank.py --directory results/v3. Add --partial to
check completed CSVs while rerunning. Requires the private predictions or
outputs of run_rank_v3, including the fresh joint-only repetitions.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import io, sparse

if __package__:
    from .audit_predictions import ROOT, TOL, auc_by_row, check, close, metrics
    from .audit_sparse import ALPHAS, BASES, METRICS, calibration_value, decide
else:
    from audit_predictions import ROOT, TOL, auc_by_row, check, close, metrics
    from audit_sparse import ALPHAS, BASES, METRICS, calibration_value, decide


def audit_validation(mat, name, mode, split, y, i, v, t):
    for key, indices in zip("IVT", (i, v, t)):
        check(np.array_equal(mat[key], indices + 1), f"invalid {key} partition")
    sel, cfg, rule = mat["selection"], mat["cfg"], mat["rule"]
    params = {
        "genbase": [(.5, .25, 1, 0, 3), (1, .25, 0, 0, 5)],
        "medical": [(.5, 1, 1, 1, 2), (1, 1, 1, .5, 3)],
        "yeast": [(79, 6, 6, .3, .1, 1), (79, 4, 4, .3, .1, 2)]
    }[name]
    sv, log = sel["validation"], sel["log"]
    check(sv.shape == (len(v), y.shape[1], 2) and np.isfinite(sv).all(), "validation scores")
    check(log.shape == (2, 8) and len(sel["options"]) == 2, "validation count")
    train, target = y[i], y[v]
    prior = train.mean(axis=0) + .01
    prior /= prior.mean()
    force = train.any(axis=1).all()
    qualities = []
    for k, row in enumerate(log):
        o = sel["options"][k]
        check(o["mode"] == mode and o["seed"] == split + 16, "wrong fit options")
        candidate = ([o["cut"], *o["gamma"], o["mix"]] if name == "yeast"
                     else [o["exponent"]])
        candidate.append(o["warm_lambda"])
        if name != "yeast":
            candidate.extend([o["weight"], o["gain"]])
        close(candidate + [o["max_iter"]], params[k], "shortlist")
        base, alpha = row[:2]
        scores = sv[:, :, k]
        check(base in BASES and alpha in ALPHAS, "calibration grid")
        h = decide(scores, base * prior**alpha, force)
        opt = max(calibration_value(target, decide(scores, b * prior**a, force))
                  for a in ALPHAS for b in BASES)
        close(calibration_value(target, h), opt, "threshold objective")
        m = metrics(target, scores, h)
        quality = (sum(m[key] for key in METRICS[:4]) + 2 * m["auc_label"]) / 6
        close(row[2:], [*(m[key] for key in METRICS[:5]), quality], "validation metrics")
        qualities.append(quality)
    idx = int(log[:, -1].argmax())
    check(sel["choice"] == idx + 1, "wrong validation winner")
    close(qualities[idx], max(qualities), "selection quality")
    for key, val in sel["options"][idx].items():
        check(np.array_equal(cfg[key], val), f"inconsistent frozen option {key}")
    base, alpha = log[idx, :2]
    close([rule["base"], rule["alpha"]], [base, alpha], "decision rule")
    close(rule["threshold"], base * prior**alpha, "threshold vector")
    check(force == bool(rule["atleastone"]), "force-one policy")
    return idx + 1, qualities[idx]


def audit_test(row, mat, val, train, x, y, t):
    cfg, rule = val["cfg"], val["rule"]
    s, h, parts = mat["S"], mat["H"], mat["parts"]
    count = y[train].sum(axis=0)
    close(mat["count"], count, "support counts")
    check(s.shape == h.shape == y[t].shape and np.isfinite(s).all(), "score dimensions")
    close(s, parts["globalScores"] + parts["local"] + parts["offset"], "components")
    if row["mode"] == "global":
        close(parts["local"], 0, "global-only fit")
    check(np.array_equal(h, decide(s, rule["threshold"], rule["atleastone"])), "test decisions")
    if cfg["cut"]:
        close(parts["offset"], np.broadcast_to(count / len(train), s.shape), "centering")
        d = len(train) + 1
    else:
        df = np.asarray((x[train] != 0).sum(axis=0)).ravel()
        d = np.count_nonzero(df) + 1
        if (count == 0).any():
            novelty = (x[t] != 0) @ (1 / (.5 + df))
            raw = parts["globalScores"] + parts["local"]
            novelty /= np.maximum(.05, .05 + raw.max(axis=1))
            cold = novelty / (1 + novelty) / (len(train) + 2)
            close(s[:, count == 0], cold[:, None], "cold-start estimate")
    m = metrics(y[t], s, h.astype(bool))
    for key in METRICS + ["valid_labels"]:
        close(float(row[key]), m[key], key)
    lab, valid = auc_by_row(y[t].T, s.T)
    check((valid & (count == 0)).sum() == int(row["unseen_valid"]), "unseen label count")
    obj = np.asarray(mat["objective"])
    check(len(obj) - 1 == int(row["iterations"]) <= cfg["max_iter"], "iteration count")
    check(np.isfinite(obj).all() and np.diff(obj).max() <= TOL, "objective descent")
    close(float(row["max_increase"]), max(0, np.diff(obj).max()), "objective increase")
    l = y.shape[1]
    close(mat["sizes"], [[l, l], [len(train) + 1, 10], [d, l * 10]], "core dimensions")
    for k, occ, (n, width), floor in zip("ABC", mat["occupied"], mat["sizes"], (.75, 2/3, .75)):
        check(len(occ) == n and np.all((occ >= 0) & (occ <= width) & (occ == np.floor(occ))),
              "invalid occupancy")
        within = 1 - occ.sum() / max(1, np.count_nonzero(occ) * width)
        check(within + TOL >= floor, "core budget")
        close(float(row["within_" + k]), within, "within")
        close(float(row["zero_" + k]), 1 - occ.sum() / (n * width), "total")
        if k == "B":
            check(np.max(occ) <= 3, "sample support")
            if row["mode"] == "global":
                close(occ[:-1], 0, "inactive local rows")
    return [(int(c), float(a), 1/valid.sum()) for c, a in zip(count[valid], lab[valid])]


def audit_file(path, name, mode, block):
    data = io.loadmat(ROOT / "data" / (name + ".mat"))
    x = data["X"]
    x = x.tocsr() if sparse.issparse(x) else x
    y = np.asarray(data["Y"], dtype=bool)
    protocol = ROOT / "protocol"
    indices = np.loadtxt((protocol if block == "main" else protocol / block) /
                         (name + ".csv"), dtype=int, delimiter=",") - 1
    check(indices.shape == (len(y), 5) and np.all(np.sort(indices, axis=0) == np.arange(len(y))[:, None]),
          "invalid split file")
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == 10, "expected 10 held-out records")
    strata = {60: [], 80: []}
    for split in range(1, 6):
        i, v, t = np.split(indices[:, split - 1], [round(.6*len(y)), round(.8*len(y))])
        tag = path.parent / "predictions" / "rank" / f"{path.stem}_{split}"
        val = io.loadmat(str(tag) + "_validation.mat", simplify_cells=True)
        choice, quality = audit_validation(val, name, mode, split, y, i, v, t)
        for pct, train in ((60, i), (80, np.r_[i, v])):
            row, = [r for r in rows if int(r["split"]) == split and int(r["train_pct"]) == pct]
            check((row["dataset"], row["mode"], row["block"]) == (name, mode, block), "CSV tags")
            close([float(row[k]) for k in ("choice", "val_quality", "base", "alpha")],
                  [choice, quality, val["rule"]["base"], val["rule"]["alpha"]], "frozen choice")
            mat = io.loadmat(str(tag) + f"_{pct}.mat", simplify_cells=True)
            strata[pct].extend(audit_test(row, mat, val, train, x, y, t))
    print(path.stem, "passed")
    for pct, values in strata.items():
        count, auc, weight = np.array(values).T
        for label, mask in (("0", count == 0), ("1-4", (count > 0) & (count < 5)), ("5+", count >= 5)):
            if np.any(mask):
                print(f"  train={pct} positives={label} labels={mask.sum()} "
                      f"AUC={np.average(auc[mask], weights=weight[mask]):.6f} "
                      f"contribution_to_1_minus_AUC={np.sum(weight[mask]*(1-auc[mask]))/5:.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "results/v3")
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    n = 0
    for name in ("genbase", "medical", "yeast"):
        for block in ("main", "extra", "fresh"):
            for mode in (("joint",) if block == "fresh" else ("joint", "global")):
                path = args.directory / f"rank_{name}_{mode}_{block}.csv"
                if not path.exists() and args.partial:
                    continue
                audit_file(path, name, mode, block)
                n += 1
    check(n > 0, "no result files")
    print(f"Passed {n}/15 files, {n*10} validation candidates and {n*10} prediction records.")


if __name__ == "__main__":
    main()
