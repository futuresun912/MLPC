"""Rebuild the secondary Medical affinity, validation rule and test scores."""
import argparse
import csv
import re
from pathlib import Path

import numpy as np
from scipy import io

if __package__:
    from .audit_predictions import ROOT, check, close, metrics
    from .audit_sparse import ALPHAS, BASES, calibration_value, decide
else:
    from audit_predictions import ROOT, check, close, metrics
    from audit_sparse import ALPHAS, BASES, calibration_value, decide


def audit(folder):
    data = io.loadmat(ROOT/"data/medical.mat")
    x = (data["X"].tocsr() != 0).astype(float)
    y = data["Y"].astype(bool)
    prior = np.zeros((x.shape[1],y.shape[1]))
    indices = re.findall(r"'[^']+', \[([0-9 ]+)\], '", (ROOT/"src/mlpc_term_prior.m").read_text())
    check(len(indices) == y.shape[1], "lexicon length")
    for j, text in enumerate(indices):
        prior[np.fromstring(text, dtype=int, sep=" ")-1, j] = 1
    with (folder/"alignment.csv").open() as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == 15, "expected 15 runs")
    for row in rows:
        name = f"rank_medical_joint_{row['block']}_{row['split']}"
        base = folder/"predictions/rank"
        src = io.loadmat(base/(name+"_validation.mat"), simplify_cells=True)
        raw = io.loadmat(base/(name+"_60.mat"), simplify_cells=True)["S"]
        dest = io.loadmat(folder/"predictions/alignment"/(name+".mat"), simplify_cells=True)
        i, v, t = (src[k].astype(int)-1 for k in "IVT")
        freq = np.asarray(x[i].sum(axis=0)).ravel()
        count = y[i].sum(0)
        hits = x[i].T @ y[i]
        cos = hits / np.sqrt(np.maximum(1, np.outer(freq, count)))
        a = np.vstack([cos[group>0].max(0) for group in prior.T])
        z = np.arange(len(count))
        r = np.exp(18*a - 1.5*np.abs(z[:,None]-z)) + 1e-12
        for _ in range(500):
            r /= r.sum(1,keepdims=True)
            r /= r.sum(0,keepdims=True)
            if np.max(np.abs(r.sum(1)-1)) < 1e-6:
                break
        close(r, dest["R"], "soft assignment")
        words = prior @ r * (1+hits) / (1+freq[:,None])
        sel = src["selection"]
        scores = sel["validation"][:,:,int(sel["choice"])-1]
        def transform(ids, pred):
            return pred - .03*pred.max(1,keepdims=True)/np.sqrt(1+count) + .1*(x[ids]@words)
        sv = transform(v, scores)
        st = transform(t, raw)
        close(sv,dest["Sv"],"validation")
        close(st,dest["S"],"test")
        p = y[i].mean(0)+.01
        p /= p.mean()
        force = y[i].any(1).all()
        b, e = float(row["base"]), float(row["alpha"])
        check(b in BASES and e in ALPHAS, "invalid threshold rule")
        best = max(calibration_value(y[v],decide(sv,m*p**n,force)) for m in BASES for n in ALPHAS)
        close(best,calibration_value(y[v],decide(sv,b*p**e,force)),"validation choice")
        h = decide(st,b*p**e,force)
        check(np.array_equal(h,dest["H"]),"decisions")
        measured = metrics(y[t],st,h)
        for k in ("acc","auc","macro","micro","auc_label"):
            close(float(row[k]),measured[k],k)
    print("Verified 15 metadata-assisted fits and decision rules.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,default=ROOT/"results/v3")
    audit(parser.parse_args().directory)
