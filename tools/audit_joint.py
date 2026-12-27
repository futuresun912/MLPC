"""Audit MLPC V3 residual transfer, fixed-weight control and fresh Rcv1s2."""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy import io

if __package__:
    from .audit_predictions import ROOT, check, close, metrics
    from .audit_sparse import decide, shortlist
else:
    from audit_predictions import ROOT, check, close, metrics
    from audit_sparse import decide, shortlist


def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def support(record, row):
    widths = record["widths"]
    for k, width, counts, floor in zip("ABC", widths, record["occ"], (.75, 2/3, .75)):
        check(np.all((counts >= 0) & (counts <= width)), "row occupancy")
        z = 1 - counts.sum() / max(1, np.count_nonzero(counts) * width)
        check(z + 1e-12 >= floor, "sparsity constraint")
        close(z, float(row["within_" + k]), k + " zeros")


def verify_scores(record, row, target, train):
    s, h, rule = record["S"], record["H"], record["rule"]
    check(np.isfinite(s).all(), "finite scores")
    prior = train.mean(0) + .01
    th = rule["base"] * (prior/prior.mean())**rule["alpha"]
    close(th, rule["threshold"], "threshold")
    check(bool(rule["atleastone"]) == train.any(1).all(), "fallback")
    check(np.array_equal(h, decide(s, th, rule["atleastone"])), "test decisions")
    z = metrics(target, s, h.astype(bool))
    for k in ("acc", "auc", "macro", "micro", "auc_label"):
        close(z[k], float(row[k]), k)
    support(record, row)


def verify_joint(mat, ds, rows, y, i, j, t):
    methods = ("global", "local", "joint", "fixed", "adaptive")
    check(len(rows) == len(methods) and tuple(r["method"] for r in rows) == methods, "methods")
    close(mat["plan"], shortlist(ds), "candidate list")
    grid = mat["grid"]
    check(grid.shape == (6, 3) and np.isfinite(grid).all(), "validation grid")
    ids = grid.argmax(axis=0) + 1
    close(mat["ids"], [*ids, ids[0], ids[0]], "selected bases")
    pred = mat["pred"]
    for index, (row, name) in enumerate(zip(rows, methods)):
        r = pred[name]
        close(mat["ids"][index], int(row["base_id"]), "base id")
        verify_scores(r, row, y[t], y[i])
        if index < 3:
            close(grid[:, index].max(), float(row["quality"]), "winning quality")
        if index >= 3:
            close(r["S"], pred["global"]["S"] + r["D"], "anchor identity")
            close(r["rule"]["threshold"], pred["global"]["rule"]["threshold"], "frozen rule")
            close(np.linalg.norm(r["D"]) / np.linalg.norm(r["S"]), float(row["local_ratio"]), "ratio")
            close(np.mean(r["shuffle"]), float(row["shuffled_auc"]), "shuffle")
            check(len(r["shuffle"]) == 20, "20 permutations")
    close(pred["global"]["D"], 0, "global should have no local component")
    close([float(rows[3][k]) for k in ("gain", "smooth")], [.15, .5], "fixed")
    hist, rule = mat["h"], pred["global"]["rule"]
    log = hist["log"]
    close(log[:, 0], [0, 0, .5, 1], "graph smoothing")
    check(np.all((log[:, 1] >= 0) & (log[:, 1] <= .2)), "gain bounds")
    best = 0
    for k in range(4):
        s = hist["scores"][:, :, k]
        m = metrics(y[j], s, decide(s, rule["threshold"], rule["atleastone"]))
        value = (m["acc"]+m["auc"]+m["macro"]+m["micro"]+2*m["auc_label"])/6
        close(value, log[k, 2], "adaptive selection")
        gap = log[k, 2] - log[best, 2]
        if gap > 1e-12 or (abs(gap) <= 1e-12 and log[best, 1] == 0 and log[k, 1] > 0):
            best = k
    check(best + 1 == hist["choice"] == int(rows[-1]["choice"]), "adaptive candidate")
    close(log[best], [float(rows[-1][x]) for x in ("smooth", "gain", "quality")], "selected option")
    for h in hist["fits"]:
        check(np.all(np.diff(h["objective"]) <= 1e-10), "residual descent")


def main(folder, blocks):
    count = 0
    for block in blocks:
        prot = ROOT / "protocol"
        if block != "main":
            prot /= block
        table = read(folder / f"joint_{block}.csv")
        check(len(table) == 75, "joint row count")
        for ds in ["birds", "emotions", "genbase"] + (["rcv1s2"] if block == "fresh" else []):
            y = io.loadmat(ROOT / "data" / (ds+".mat"), variable_names=["Y"])["Y"].astype(bool)
            n = len(y)
            perm = np.loadtxt(prot / (ds+".csv"), dtype=int, delimiter=",") - 1
            check(perm.shape == (n,5) and np.all(np.sort(perm, axis=0) == np.arange(n)[:,None]), "permutations")
            rcv = ds == "rcv1s2"
            source = read(folder / "rcv_fresh.csv") if rcv else table
            for col in range(5):
                i, j, t = np.split(perm[:, col], [round(.6*n), round(.8*n)])
                rows = [r for r in source if r["dataset"] == ds and int(r["split"]) == col + 1]
                fname = f"rcv/fresh_{col+1}.mat" if rcv else f"joint/{block}_{ds}_{col+1}.mat"
                mat = io.loadmat(folder / "predictions" / fname, simplify_cells=True)
                for k, expected in zip("IJT", (i,j,t)):
                    check(np.array_equal(mat[k], expected+1), "partition " + k)
                if rcv:
                    check(len(rows) == 1, "one Rcv1s2 row")
                    verify_scores(mat, rows[0], y[t], y[i])
                    check(np.all(np.diff(mat["h"]["objective"]) <= 1e-10), "Rcv1s2 descent")
                else:
                    verify_joint(mat, ds, rows, y, i, j, t)
                count += len(rows)
    print(f"Verified {count} held-out score matrices, rules and support counts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "results/v3")
    parser.add_argument("--blocks", nargs="+", default=["main","extra","fresh"])
    args = parser.parse_args()
    main(args.directory, args.blocks)
