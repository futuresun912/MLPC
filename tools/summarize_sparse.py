"""Rebuild the V2 comparison tables from per-split CSVs. No MAT files needed."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
PAPER = ("acc", "auc", "macro", "micro")
EXTRA = ("auc_label", "auc_example_valid")
SUPPORT = tuple(f"{name}_{k}" for name in ("zero", "within", "empty") for k in "ABC")


def read(file):
    with file.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(file, rows):
    with file.open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def five(rows, dataset, track, field="track"):
    subset = sorted((r for r in rows if r["dataset"] == dataset and r[field] == track),
                    key=lambda r: int(r["split"]))
    if [int(r["split"]) for r in subset] != list(range(1, 6)):
        raise ValueError(f"Missing or duplicate splits for {dataset}/{track}")
    return subset


def values(rows, metric):
    scores = [float(r[metric]) for r in rows]
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in scores):
        raise ValueError(f"Invalid {metric} value")
    return scores


def summarize(rows, dataset, track, metric, ref, **tags):
    xs = values(rows, metric)
    key = "auc" if metric in EXTRA else metric
    target = float(ref[key]) if key in ref else None
    return dict(**tags, dataset=dataset, track=track, metric=metric,
                paper_mean=target, paper_sd=ref.get(key + "_sd"),
                mean=mean(xs), sd=stdev(xs), minimum=min(xs), maximum=max(xs),
                delta=None if target is None else mean(xs) - target,
                at_least_paper=None if target is None else int(mean(xs) >= target),
                splits_at_least=None if target is None else sum(x >= target for x in xs),
                **{f"split_{i}": x for i, x in enumerate(xs, 1)})


def compare(ref, ctrl, dataset, track, metric, control):
    a, b = values(ref, metric), values(ctrl, metric)
    diffs = [x - y for x, y in zip(a, b)]
    return dict(dataset=dataset, track=track, metric=metric, control=control,
                joint=mean(a), baseline=mean(b), delta=mean(diffs), paired_sd=stdev(diffs),
                better=int(mean(diffs) > 1e-10), tied=int(abs(mean(diffs)) <= 1e-10),
                better_splits=sum(d > 1e-10 for d in diffs))


def main(folder):
    refs = read(ROOT / "protocol/table_iii.csv")
    iv = read(ROOT / "protocol/table_iv.csv")
    rows, variants, comparisons = [], [], []
    for block, path in (("main", folder), ("extra", folder / "extra")):
        for ref in refs:
            ds = ref["dataset"]
            raw = read(path / (ds + ".csv"))
            for track in ("sparse", "linear", "terms") if ds == "medical" else ("sparse", "linear"):
                selected = five(raw, ds, track)
                for metric in PAPER + EXTRA + SUPPORT:
                    row = summarize(selected, ds, track, metric, ref, block=block)
                    if metric.startswith(("within_", "zero_")):
                        floor = 2/3 if metric.endswith("B") else .75
                        if row["minimum"] + 1e-10 < floor:
                            raise ValueError(f"Support budget violation in {block}/{ds}/{track}/{metric}")
                    rows.append(row)
    integration = read(folder / "integration.csv")
    for ref in iv:
        ds, variant = ref["dataset"], ref["variant"]
        raw = read(folder / (ds + ".csv"))
        trials = raw if variant == "p22" else read(folder / f"control_{variant}.csv")
        for track in ("sparse", "linear"):
            joint = five(raw, ds, track)
            other = five(trials, ds, track)
            for metric in PAPER + ("auc_label",):
                variants.append(summarize(other, ds, track, metric, ref, variant=variant))
            if variant != "p22":
                continue
            for ctrl in ("global", "local", "ridge"):
                other = five(read(folder / f"control_{ctrl}.csv"), ds, track)
                for metric in PAPER + ("auc_label",):
                    comparisons.append(compare(joint, other, ds, track, metric, ctrl))
                    if track == "linear":
                        comparisons.append(compare(five(integration, ds, "joint", "variant"),
                            five(integration, ds, ctrl, "variant"), ds, "v1_retuned", metric, ctrl))
    # Compare to the strongest printed competitor, never used for selection.
    best = {}
    for line in read(ROOT / "protocol/baselines_iii.csv"):
        key = (line.pop("dataset"), line.pop("metric"))
        score = max(map(float, line.values()))
        names = "|".join(k for k, v in line.items() if float(v) == score)
        best[key] = names, score
    for row in rows:
        names, score = best.get((row["dataset"], row["metric"]), (None, None))
        row.update(best_printed_baseline=names, best_baseline_mean=score,
                   vs_best_baseline=None if score is None else row["mean"] - score)
    save(folder / "summary.csv", rows)
    save(folder / "variants.csv", variants)
    save(folder / "comparisons.csv", comparisons)
    for tr in ("sparse", "linear"):
        for label, entries in (("main", rows), ("extra", rows), ("IV", variants)):
            take = [x for x in entries if x["track"] == tr and x.get("block", "IV") == label]
            for auc in ("auc", "auc_label"):
                hits = [x["at_least_paper"] for x in take if x["metric"] in ("acc", auc, "macro", "micro")]
                print(f"{label} {tr} {auc} {sum(hits)}/{len(hits)}")
    for tr in ("sparse", "linear", "v1_retuned"):
        for c in ("global", "local", "ridge"):
            entries = [x for x in comparisons if x["track"] == tr and x["control"] == c and x["metric"] in PAPER]
            print(tr, c, "wins/ties/total", sum(x["better"] for x in entries),
                  sum(x["tied"] for x in entries), len(entries))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=ROOT / "results/v2")
    main(parser.parse_args().directory)
