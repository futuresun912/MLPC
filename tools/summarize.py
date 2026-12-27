"""Aggregate five splits without selecting a different model for each metric."""
import argparse
import csv
import math
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ["acc", "auc", "macro", "micro"]
TRACKS = ("linear", "extended")


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write(path, records):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def summarize(folder):
    ref = read(ROOT / "protocol/table_iii.csv")
    all_rows, comparisons = [], []
    for paper in ref:
        name = paper["dataset"]
        rows = []
        for i in range(1, 6):
            pair = read(folder / "main" / f"{name}_{i}.csv")
            if (tuple(r["track"] for r in pair) != TRACKS
                    or any(r["dataset"] != name or int(r["split"]) != i for r in pair)):
                raise ValueError(f"Missing, duplicated or mixed rows for {name}, split {i}")
            rows.extend(pair)
        all_rows.extend(rows)
        for track in TRACKS:
            run = [r for r in rows if r["track"] == track]
            for key in METRICS + ["auc_label", "auc_example_valid"]:
                values = [float(x[key]) for x in run]
                if any(not (math.isfinite(v) and 0 <= v <= 1) for v in values):
                    raise ValueError(f"Invalid metric {key} for {name}")
                metric = "auc" if key.startswith("auc") else key
                target = float(paper[metric])
                avg = st.mean(values)
                comparisons.append(dict(dataset=name, track=track, metric=key, paper_mean=target,
                                        paper_sd=float(paper[metric+"_sd"]), mean=avg,
                                        sd=st.stdev(values), delta=avg-target,
                                        at_least_paper=int(avg >= target),
                                        wins_in_five=sum(v >= target for v in values),
                                        **{f"split_{j+1}": v for j, v in enumerate(values)}))
    write(folder / "all_splits.csv", all_rows)
    write(folder / "metrics.csv", comparisons)
    for track in TRACKS:
        for convention in ["auc", "auc_label", "auc_example_valid"]:
            selected = [x for x in comparisons if x["track"] == track
                        and x["metric"] in {"acc", convention, "macro", "micro"}]
            print(f"{track}, {convention}: {sum(r['at_least_paper'] for r in selected)}/{len(selected)}"
                  " means at least as high as the reported MLPC entries")
    return comparisons


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="?", type=Path, default=ROOT / "results")
    summarize(parser.parse_args().results)
