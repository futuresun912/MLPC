"""Build V3 mean/SD tables and paired diagnostics from public per-fit CSVs."""
import argparse
from pathlib import Path
from statistics import mean
if __package__:
    from .summarize_sparse import ROOT, read, save, five, summarize, compare, PAPER
else:
    from summarize_sparse import ROOT, read, save, five, summarize, compare, PAPER

METRICS = PAPER + ("auc_label",)
BLOCKS = ("main", "extra", "fresh")


def synthetic(folder, v2):
    rows = []
    for setting, reference, current in (
            ("order_free", folder/"recovery_v2_free.csv", "recovery"),
            ("ordered", v2/"recovery.csv", "recovery_ordered"),
            ("permutation", v2/"order_free.csv", "recovery_stress"),
            ("nominal", folder/"recovery_v2_nominal.csv", "recovery_nominal")):
        def load(path, panel, penalty):
            items = [r for r in read(path) if int(r["panel"]) == panel and r["penalty"] == penalty
                     and r.get("order", "ordered") == "ordered"]
            if len(items) != 5:
                raise ValueError(f"Incomplete recovery group in {path}")
            return sorted(items, key=lambda r: int(r["seed"]))
        for panel in (1, 2):
            old = load(reference, panel, "exclusive")
            new = load(folder/(current + ".csv"), panel, "exclusive")
            ridge = load(folder/(current + ".csv"), panel, "ridge")
            if not [r["seed"] for r in old] == [r["seed"] for r in new] == [r["seed"] for r in ridge]:
                raise ValueError("Unpaired recovery seeds")
            for r in new + ridge:
                for k, target in zip("ABC", (.75, 2/3, .75)):
                    if float(r[k+"_within_zero"]) < target-1e-10 or float(r["increases"]) > 0:
                        raise ValueError("Recovery support or objective violation")
            for metric in ("A_support_f1", "B_support_f1", "C_support_f1", "probe_rel_rmse"):
                a, b, c = [[float(r[metric]) for r in z] for z in (old, new, ridge)]
                direction = -1 if metric == "probe_rel_rmse" else 1
                rows.append(dict(setting=setting, panel=panel, metric=metric, v2=mean(a), v3=mean(b),
                                 v3_ridge=mean(c), delta=mean(b)-mean(a),
                                 improved_seeds=sum(direction*(y-x)>1e-10 for x,y in zip(a,b))))
    save(folder/"recovery_summary.csv",rows)


def main(folder, v2):
    summary, paired = [], []
    for block in BLOCKS:
        joint = read(folder / f"joint_{block}.csv")
        for ref in read(ROOT / "protocol/table_iii.csv"):
            ds = ref["dataset"]
            if ds in ("birds", "emotions"):
                track = "adaptive"
                fits = five(joint, ds, track, "method")
            elif ds == "rcv1s2":
                track = "sparse"
                if block == "fresh":
                    fits = read(folder / "rcv_fresh.csv")
                else:
                    fits = five(read((v2 if block == "main" else v2/block)/"rcv1s2.csv"), ds, track)
            else:
                track = "rank_joint_60"
                fits = [r for r in read(folder/f"rank_{ds}_joint_{block}.csv") if r["train_pct"]=="60"]
            if [int(r["split"]) for r in fits] != list(range(1,6)):
                raise ValueError(f"Incomplete group {ds}/{block}")
            for metric in METRICS + ("within_A", "within_B", "within_C"):
                row = summarize(fits,ds,track,metric,ref,block=block)
                if metric.startswith("within") and row["minimum"] < (2/3 if metric=="within_B" else .75)-1e-10:
                    raise ValueError(f"Support violation {ds}/{block}")
                summary.append(row)
        for ds in ("birds","emotions","genbase"):
            for method in ("joint","fixed","adaptive"):
                a = five(joint,ds,method,"method")
                for control in ("global","local"):
                    b = five(joint,ds,control,"method")
                    for metric in METRICS:
                        paired.append(dict(block=block,**compare(a,b,ds,method,metric,control)))
        for auc in ("auc","auc_label"):
            selection = [r for r in summary if r["block"]==block and r["metric"] in ("acc",auc,"macro","micro")]
            gaps = [r["dataset"]+"/"+r["metric"] for r in selection if not r["at_least_paper"]]
            print(block,auc,len(selection)-len(gaps),"/",len(selection),"misses",gaps)
    save(folder/"summary.csv",summary)
    save(folder/"comparisons.csv",paired)
    synthetic(folder,v2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",nargs="?",type=Path,default=ROOT/"results/v3")
    parser.add_argument("--v2",type=Path,default=ROOT/"results/v2")
    args = parser.parse_args()
    main(args.directory,args.v2)
