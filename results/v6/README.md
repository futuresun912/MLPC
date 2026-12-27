# V6 experiments

## Table III

The [paper references](../../protocol/table_iii.csv) compare to one set of scores and decisions per [fit](fits.csv). ACC is example Jaccard. Macro F1 includes all labels. Micro F1 pools binary decisions. Both AUC definitions give ties half credit. Example AUC assigns zero to rows without a comparable pair. Label AUC drops columns without both classes. The original AUC convention and exact indices are unavailable. Counts use unrounded means.

| Five-split block | Example AUC convention | Label AUC convention |
|---|---:|---:|
| main | 24/24 | 22/24 |
| extra | 24/24 | 23/24 |
| fresh | 24/24 | 22/24 |
| v4 | 24/24 | 24/24 |
| v5 | 24/24 | 22/24 |
| v6 | 24/24 | 24/24 |
| All 30 splits | 24/24 | 23/24 |

Each split uses 60% for training, 20% for validation and 20% for testing. The [V6 permutations](../../protocol/v6) use NumPy default_rng seeds 88001–88005 separately for each dataset size. The first 25 splits were available during development. V6 recipes were fixed before scoring the new block. Splits overlap, so the [SDs](summary.csv) describe variation across dependent holdouts. These counts do not establish statistical superiority. Under example AUC 710/720 individual metrics clear the reference. Under label AUC, Medical clears .958 on 16/30 splits and Yeast clears .758 on 20/30.

[Paired comparisons](comparisons.csv) use V5 on the same indices, including the five added splits. Each of Medical and Yeast wins 23 and loses seven label AUC comparisons. On the historical 25, Medical improves from .94811 to .95310 and Yeast from .75456 to .75990. The five new means are .96448 and .76222. On all 30, Medical goes from .94968 to .95500 and Yeast from .75453 to .76029. All five Yeast averages improve, although new-block Macro F1 drops .00251. Medical gains .00066 in example AUC with small decreases in ACC (.00017), Macro F1 (.00077) and Micro F1 (.00013), each from just one split.

## Model changes and controls

- **Medical.** Use the same sparse ranking TT as the matched V5 control, retaining [V5 positive log-lift](../v5/README.md) for labels with at least three training positives. Below the .1 ceiling, labels with one or two positives receive log-lift evidence divided by the square root of query length, multiplied by five times the smoothed mean inverse document frequency. For labels without positives, each query has one shared novelty score. Discount its rarity for extra labels on the nearest weighted cosine neighbor and compare it with the strongest seen-label score and excess joint evidence. These scores cannot distinguish two unseen labels. No external dictionary enters this comparison.
- **Yeast.** Reuse the V5 model and nine-channel leave-one-out representation. Add .2 times the standardized pooled feature times training label SD for labels with at least 4% prevalence. Shrink the combined centered score by .75. For labels below 4% with at least five positives, find labels with prevalence between 10% and 80% present in over 95% of those positives. Add .12 times the difference between the minimum linked score and minimum linked prevalence. Links come from training labels only. Removing the links or pooled features lowers average label AUC by .00279 or .00295, respectively. Removing pooling raises Micro F1 by .00221. Both V4 and V5 maps now handle constant labels explicitly.
- **Other datasets.** Retain the [V4 recipes](../v4/README.md#estimators) for Birds, Emotions, Genbase and Rcv1s2. We reused the 100 unchanged historical records and trained the 20 new fits. All 60 Medical and Yeast fits were rebuilt with matched V5 controls sharing their tensor cores. The full V6 runner rebuilds all 180. [Feature overlap](overlap.csv) matters for Genbase. An average 98.8 of 132 test rows match a training feature row. On unmatched rows, mean ACC is .96291 and Macro F1 is .59418.
- **Personalization.** [Disabling Weber interpolation](controls.csv) keeps the decision rule and recomputes offsets. Enabling it improves average Macro F1 by .00319 on Medical and .00108 on Yeast while reducing label AUC by .00211 and .00005. The fixed-model comparison leaves the question of a consistent advantage open. See also the earlier [matched experiments](../v4/README.md#what-the-evidence-supports) and [Table IV variants](../v2/variants.csv). V6 does not repeat the Table IV study.
- **Coverage.** [Medical label/split strata](coverage.csv) pool valid labels. The 127 cases with one or two positives improve from .92045 to .95150. The 73 of 913 cases with zero positives improve from .67753 to .69012. Weighting each split equally, this last group accounts for .02431 of the .04500 gap from perfect AUC.
- **Extra information.** The separate Medical lexicon uses V2 token groups and V3 alignment. It adds external knowledge and reaches .98056 label AUC. The independent [deployment study](development.csv) freezes recipe and rule, refits on train plus validation and retains the test set. With 80% for fitting, Medical and Yeast reach .96491 and .77066. Neither change enters the primary scores.

## Sparse recovery

The minimum pooled zero fractions within nonempty rows of the 180 fits are 75.00%, 70.00% and 79.99% in A, B and C. These are explicit constraints inspired by Fig. 3 and exclude feature maps and score corrections. The second synthetic panel specifies 40%, 20% and 0% inactive groups. Recovering their number by construction does not identify the correct rows. B inactive-row F1 is .59643.

The [synthetic study](recovery_summary.csv) estimates group signal strength by squaring the mean absolute response on normalized inputs, weights the common group by 1.5 and protects routes with more than .45 of the estimated energy. It assumes shared admissible edges across feature slices and known budgets, with no ground truth passed to the fit. Pilot seeds 19301–19330 are excluded. The 70 comparisons combine [50 earlier cases](../v5/README.md#sparse-cores-and-what-can-be-recovered) and 20 new cases using seeds 23501–23510 on two panels. Permutations count once. The probe is relative Frobenius error on the effective coefficient maps for new features of the same individuals. The zero map gives 1.

| Exclusive fits | V3 | V5 | V6, cap 50 | V6, cap 250 |
|---|---:|---:|---:|---:|
| A support F1 | .94743 | .94743 | .94743 | .94743 |
| B support F1 | .86850 | .88464 | .88460 | .88620 |
| C support F1 | .44110 | .42632 | .45505 | .45338 |
| C magnitude AUC | .63073 | .62136 | .63970 | .63847 |
| Probe relative RMSE | 1.20480 | 1.06058 | 1.08146 | 1.12643 |
| Training relative RMSE | .03235 | .02001 | .04843 | .02663 |
| Mean sweeps | 238.21 | 210.56 | 50.00 | 233.30 |

C support F1 improves in 42 cases, ties in 11 and worsens in 17 against V5. On the new 20 it rises from .42139 to .45225. The matched V6 ridge control reaches .45507 and probe error 1.08149 across all 70. The evidence for superiority of the exclusive penalty remains weak.

### Optional fixed-support experiment

[Stage records](projection.csv) and [paired summaries](projection_summary.csv) cover 25 figure-layout seeds on two panels, each with two initial penalties. The 50 cases per penalty use seeds 1–5, 23501–23510 and ten additional seeds 24501–24510. This population differs from the 70 above. Stage 1 is the 50-sweep fit. Stage 2 freezes A, B and the actual C mask and minimizes squared residuals plus a ridge penalty on the effective maps with a small isotropic stabilizer. The penalty column identifies stage 1. Stage 2 has its own objective, omitting a constant orthogonal residual. Compare objectives within each stage only.

The implementation groups features by identical masks, whitens their active map Gram matrices, compresses responses onto the observable subspaces and solves a dual ridge system. The stabilizer is 1e-7 times the mean Gram diagonal and the ridge scale is the mean squared whitened design row norm. Fitting uses observed X and Y only. A test compares with direct regression, including nonuniform masks.

After exclusive initialization, mean probe error falls from 1.04874 to .96789 in this subset, improving 33/50 cases. For the 20 new cases it falls from 1.09691 to .97011. Support is unchanged. Training error increases from .05360 to .55128 and the second panel improves in only 11/25 cases. Ridge initialization gives .96789 after refitting as well. This diagnostic applies to small synthetic problems and is disabled for the real-data benchmark.

## Speed and reproduction

[CPU timings](cache_speed.csv) compare the same estimator with cached geometry, with and without packing the sparse contraction. Each row uses seven alternating warmed calls, excluding setup. All measured scores and decisions match exactly. Medical single-query speedups range from 1.50× to 1.95×, 32-query batches from 1.24× to 1.35×. Genbase single-query speedups range from 1.10× to 1.17×, while full batches range from .968× to 1.010×. These do not measure training speed. The 50-sweep cap affects synthetic fits only.

Run from the repository root after [data preparation](../../README.md#reproduction). The default path needs no MEX file. Numerical checks used GNU Octave 9.4 and single-threaded OpenBLAS. MATLAB R2021a was checked statically.

~~~matlab
setup_mlpc
test_v6
test_projection_v6
test_recovery_v6
out = fullfile('rerun','v6');
run_v6(out)
test_refit_v6('v6',1,out)
refit_development_v6(out)
reproduce_recovery_v6(out)
run_projection_v6(fullfile(out,'projection.csv'));
time_v6(fullfile(out,'cache_speed.csv'))
~~~

~~~sh
python tools/audit_v6.py --directory rerun/v6 --refits
python tools/audit_projection_v6.py --directory rerun/v6
~~~

The prediction audit reconstructs split membership, decisions, scores, sparsity and monotonicity checks. It also verifies validation calibration over 66 candidates for Medical, the lexicon arm and Yeast, and rebuilds the Yeast links. To recompute published summaries from CSVs only, use the commands below without the raw data.

~~~sh
python tools/audit_v6.py --summary-only
python tools/audit_projection_v6.py
~~~

~~~matlab
setup_mlpc
summarize_recovery_v6('results/v6')
~~~
