# V5 experiments

## Table III and the second AUC definition

Each row in [fits.csv](fits.csv) describes one held-out prediction matrix. ACC is example Jaccard, Macro F1 includes all labels and Micro F1 pools binary decisions. AUC gives ties half credit. Example AUC counts rows with no comparable pair as zero. Label AUC averages only over columns with both classes. The [published MLPC reference](../../protocol/table_iii.csv) is read by the summary code. The original split indices and AUC aggregation are unknown.

| Block | Means meeting target with example AUC | With label AUC | Medical label AUC | Yeast label AUC |
|---|---:|---:|---:|---:|
| main | 24/24 | 21/24 | .94615 | .75030 |
| extra | 24/24 | 23/24 | .94630 | .76196 |
| fresh | 24/24 | 22/24 | .94747 | .75438 |
| v4 | 24/24 | 23/24 | .94987 | .76099 |
| v5 | 24/24 | 22/24 | .95073 | .74519 |
| All 25 | 24/24 | 22/24 | .94811 | .75456 |

The [V5 permutations](../../protocol/v5) use NumPy default_rng with seeds 73001 through 73005, generated separately for each dataset size. The first four blocks were available during development. The new five splits use recipes frozen before evaluating them. Each split reserves 60% for fitting, 20% for calibration and 20% for testing. Rows recur across splits. These are paired descriptive comparisons on six public datasets, with no claim of independent samples or significance.

[Means and standard deviations](summary.csv) use unrounded scores. Of 600 individual comparisons with example AUC, 592 meet the published means. The eight misses involve Birds ACC and AUC, Emotions AUC twice and Macro F1 once, and Genbase ACC, AUC and Macro F1. Changing the AUC convention leaves two aggregate gaps, .00989 on Medical and .00344 on Yeast. On the new block, Yeast label AUC gains .00780 over the matched V4 control while Micro F1 falls .00172. Its 25-split Micro F1 gain is .00031.

## Models and matched checks

The four unchanged [V4 recipes](../v4/README.md#estimators) are retained for Birds, Emotions, Genbase and Rcv1s2. Their 80 historical prediction records were reused and their five new runs per dataset were fitted from scratch. All 50 Medical and Yeast runs were refitted, as were their Yeast V4 controls. Both Medical corrections share one fitted TT. The checker reproduces the archived V4 metrics on the 120 common splits. A fresh run of run_v5 rebuilds all 150 primary fits.

- **Medical.** Rank candidates and the .1 low-score ceiling follow V4. For a token and label with observed training count w and expected count e under independence, the V5 evidence is w times the positive part of log((.1+w)/(.1+e)), divided by (df+.1)^.3 and (label count+1)^.7. Divide each document total by the square root of length and by .6 plus the strongest nonnegative score among seen labels. Zero-positive labels share a rarity score adjusted for the number of extra labels in the closest weighted cosine neighbor. The method cannot distinguish two labels with no training positives. There is no external dictionary. Recalibrate each correction on validation, then maximize (ACC + example AUC + Macro F1 + Micro F1 + 2 × label AUC)/6 with V4 winning ties. The new correction wins 20/25 validation selections. Label AUC improves on 17 test splits, ties on five and decreases on three.
- **Yeast.** The original 79/24 feature partition and eight leave-one-out kernel regressions are retained. A ninth channel uses the second view, scaling distances by the geometric mean of fifth-neighbor distances. Each training row excludes its own label. Pool the eight standardized channels with 80% weight and the local one with 20%. Standardize and compress with asinh, then add radially weighted linear and quadratic terms. These 246 columns and a bias feed one sparse TT. Thresholds alone use validation labels. Label AUC improves on 24/25 splits and example AUC on 25/25. Cubic kernel factorization and quadratic storage remain.
- **Controls.** [Paired comparisons](comparisons.csv) report gains, paired SD and win/tie/loss counts. The [no-local control](controls.csv) disables Weber interpolation in the fitted model before recomputing nonlinear offsets, keeping the decision rule. Both datasets gain in average Macro F1 with the local term. Other changes are mixed, including a .00131 Medical label AUC loss. This fixed-model ablation differs from fitting a global-only competitor. See also the [Fig. 4 study](../v4/README.md#what-the-evidence-supports) and [four-penalty comparisons](../v2/variants.csv). These results do not establish consistent superiority of personalization or of a particular penalty.
- **Coverage.** [Medical counts](coverage.csv) include 63 of 761 valid label/split cases with no training positives. Pooled AUC in this stratum rises from .66394 to .67144. The stratum contributes .02663 to the mean gap of .05189 from perfect AUC. The 1–4 positive stratum reaches .93729, and 5+ reaches .98352. [Exact feature overlap](overlap.csv) is substantial on Genbase, averaging 99.24/132 held-out rows with training matches. Restricting evaluation to the remaining rows reduces average ACC from .99111 to .96765 and Macro F1 from .72498 to .59690.
- **Deployment only.** [Separate refits](development.csv) use 80% of rows after freezing the selected recipe and threshold. The same 20% stays held out. For Medical the zero-positive count falls to 49/761 and label AUC reaches .95697. Yeast reaches .76540. The new five-run means are .95272 and .75981. None of these 50 runs enters the main comparison.

## Sparse cores and what can be recovered

Across 150 primary fits, minimum fractions of exact zeros pooled over nonempty rows are 75.00%, 70.00% and 79.99% in A, B and C. These are explicit support constraints inspired by Fig. 3. They count the fitted cores only. Kernel features, indices and offsets also contribute to model storage. The synthetic second panel enforces 40%, 20% and 0% inactive groups. Such rates are separate from recovery of their positions.

Development used seeds 17301–17312, excluded from the [synthetic comparison](recovery_summary.csv). V5 discounts the contribution of shared group power when allocating local edges. The 50 paired exclusive fits combine seeds 1–5 and 21301–21310 in [V3](main3.csv), [V4](main4.csv) and [V5](main5.csv), [permutation stress](stress5.csv) seeds 501–505 counted once, and [nominal layout](nominal5.csv) seeds 601–605, each with two panels. Rows permuted in the stress test reproduce the aligned patterns.

| Metric | V3 | V4 | V5 |
|---|---:|---:|---:|
| A support F1 | .94438 | .94438 | .94438 |
| B support F1 | .86338 | .87700 | .87675 |
| C support F1 | .44281 | .42245 | .42828 |
| New-feature relative RMSE | 1.22741 | 1.08616 | 1.07893 |
| Training relative RMSE | .03125 | .01565 | .01588 |

C improves over V4 in 21 pairs, ties in 11 and declines in 18. On the 10 new seeds, C rises from .43069 to .43533 and new-feature relative RMSE worsens from 1.10305 to 1.10466. The aggregate V5 probe error remains above the zero-predictor reference of 1. The matched ridge control gives C F1 .42773 and probe error 1.07888. The near tie limits claims about the exclusive penalty.

[Identifiability](identifiability.csv) conditions on the actual X, A, B and C mask, under the reconstructed repeated support. For 15 draws per panel there are 1,280 active C coefficients and observation ranks 307 and 227. The complete coefficient maps have ranks 1,280 and 680. Thus 973 and 453 independent changes of the effective maps are invisible on training rows. A unit test constructs perturbations that preserve the support and training response but change the effective map. Under independent standard Gaussian active entries and observation noise variance .01, minimum conditional mean squared error for new standard normal features of the same individuals averages .59527 and .50738 relative to expected target energy. This ratio of expectations has a different scale from the per-fit relative RMSE above. The calculation concerns coefficient values under the assumed mask. It neither bounds support F1 nor identifies the paper's missing slices.

## Efficiency

[Packed Rcv1s2 inference](cache_speed.csv) uses the same fits and cached geometry as compile_v4. Short queries access the transposed sparse core. From 128 rows onward, the cache uses occupied rows by channel if the extra dense blocks fit within 64 MiB. Three warmed repetitions per batch on each of two splits give 3.74–4.54× speedup at one row, 1.47–1.63× at 32, 1.10–1.14× at 128 and 1.32–1.34× at 1,200. All scores and decisions coincide. Cache construction costs .20–.34 additional CPU seconds. For streaming, compile_v5(p,true) runs all 64 Weber iterations so unrelated rows do not influence the stopping time. The default preserves the original batch tolerance.

The [optional Yeast MEX](yeast_speed.csv) computes Manhattan distances using the original coordinate order. Over two splits, combined CPU time gives 1.60× faster fit including calibration and 3.11× faster inference on validation rows. Models, objectives, scores, binary predictions and score components match exactly. These measurements use GNU Octave 9.4 and single-threaded OpenBLAS. They exclude C++ compilation and do not measure MATLAB runtime.

## Reproduction

Follow the [data instructions](../../README.md#reproduction) first. From the project root run the following commands.

~~~matlab
setup_mlpc
test_v5
test_yeast_v5
test_recovery_v5
test_identifiability_v5
out = fullfile('rerun','v5');
run_v5(out)
test_refit_v5('v5',1,out)
refit_development_v5(out)
reproduce_recovery_v5(out)
identifiability_v5(fullfile(out,'identifiability.csv'))
time_v5(fullfile(out,'cache_speed.csv'),3)
~~~

Only the optional acceleration below needs a configured C++ compiler. Octave also needs mkoctfile.

~~~matlab
folder = build_yeast_mex();
test_yeast_mex
time_yeast_v5(out)
rmpath(folder)
clear mlpc_yeast_l1_mex
~~~

Use the first Python command to regenerate the public summaries from CSV files. The second independently checks the raw results of the preceding MATLAB commands. Omit --refits if skipping the deployment experiment. For a private distribution with saved predictions, omit --directory rerun/v5 to check results/v5.

~~~bash
python tools/audit_v5.py --summary-only
python tools/audit_v5.py --directory rerun/v5 --refits
~~~
