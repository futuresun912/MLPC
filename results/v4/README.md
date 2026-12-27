# MLPC V4 experiments

## Table III

The [published reference](../../protocol/table_iii.csv) is the MLPC column of Lin et al., ICDM 2023. The [summary](summary.csv) uses the same predictions under two possible AUC definitions. The model never reads the target table. The first three blocks were available during development. The fourth applies the frozen recipes to five new permutations. All four blocks use the same six datasets, so repeated results are dependent. No original random index files or exact AUC convention were available.

| Block | Five-run means at target with example AUC | With label AUC | Medical label AUC | Yeast label AUC |
|---|---:|---:|---:|---:|
| main | 24/24 | 21/24 | .94444 | .74376 |
| extra | 24/24 | 22/24 | .94684 | .75417 |
| fresh | 24/24 | 22/24 | .94419 | .74758 |
| v4 | 24/24 | 22/24 | .94959 | .75235 |
| All 20 splits | 24/24 | 22/24 | .94627 | .74947 |

The five additional columns of each [V4 permutation file](../../protocol/v4) use NumPy default_rng (PCG64) seeds 61001 through 61005. Each column contains a one-based permutation drawn separately for that dataset size. Each fit uses the first 60% of rows. Validation selects parameters or thresholds through 80%. The last 20% are the test set. [Metrics](../../protocol/README.md#metrics) include example Jaccard, AUC with half credit for ties, Macro F1 and Micro F1. Example AUC assigns zero to rows without pairs. Label AUC excludes constant columns. One score matrix and one decision rule are used per fit.

The 20-run V4 means improve over V3 on 16 of 24 primary comparisons and equal it on the eight unchanged Genbase and Rcv1s2 entries. Across separate five-run blocks the counts are 52 wins, 40 ties and 4 losses. On individual splits 477/480 primary measurements meet the printed means. The three misses are Emotions example AUC twice and Macro F1 once in the extra block. These descriptive counts do not establish statistical superiority over baselines. Genbase label AUC for main remains .99384 against .995.

## Estimators

The [original solver](../../src/mlpc_fit.m) follows the ESTF objective. V4 extends the constrained V2/V3 estimators with fixed dataset-specific recipes and early stopping. Training and test examples are rows. Keep feature order fixed, supply binary targets and reserve a separate validation set. A frozen model can be used one query at a time. Compile again after changing any fitted parameters.

- **Birds and Emotions.** Fit the global anchor using the V3 validation grid. Build a training graph with up to 15 other neighbors, using cubed positive cosine. Learn sparse local coefficients in the normalized anchor label basis. For dense training data with empty targets, compute similarity using bounded features weighted by their covariance with the labels. Blend the labels and their neighbor averages equally and subtract .35 times the common channel. The candidate gains are 0, .15 and .30. For dense training data without empty targets, concatenate normalized features and global scores, train on neighboring targets and subtract the common channel. The candidate gains are 0, .25 and .50. The global fit uses all training rows. Only the graph edges exclude the row itself. Validation selects one gain with the original threshold fixed, preferring zero on ties. At inference, five neighbors determine the Weber interpolation.
- **Genbase and Rcv1s2.** Refit the V3 sparse ranking and single-candidate sparse recipes respectively. The separate Genbase personalization control uses sparse graph residuals with gains 0, .15 and .30. It cannot replace the primary fit based on a test result.
- **Medical.** The same two rank candidates as V3 are chosen on validation. For each observed training token and label, take the positive excess count over independence and divide by the square root of the smoothed marginal counts and an extra label-count factor. For nonnegative document evidence e after length normalization, add max(0, .1 − score) × e/(e + .01) to the rank score. This preserves scores above .1. Labels with no training positives share a bounded rarity score scaled by the strongest prediction among seen labels. No external dictionary, token names, label names or other annotation source is used. Validation recalibrates thresholds. This offset is separate from the sparse TT.
- **Yeast.** Eight kernel ridge regressions use the 79/24 feature partition, adjacent sums and differences, and joint kernels. The training channels use analytic leave-one-out prediction with a leave-one-out target mean. Centers, distance scales and channel standardization use all training rows. The test checks the raw calculation against explicit refitting followed by the same normalization. The resulting 112 columns feed a single sparse TT with one sweep and local gain .1. The feature construction still has cubic factorization cost. The feature split and derived views are experimental choices.

## What the evidence supports

**Personalization.** For the three Fig. 4 datasets, [controls](controls.csv) include independently tuned local-only fits and the selected global anchors. The other diagnostics remove the individualized channels while preserving the common rescaling, or permute the training-local rows 20 times and average each resulting metric. In each case, compare on the same test indices. The saved local objective is for the sparse codes before gain selection, including when the gain is zero.

| Comparison with V4 | 20-run means, win / tie / loss | New five-run block, win / tie / loss |
|---|---:|---:|
| Global anchor | 9 / 3 / 0 | 8 / 4 / 0 |
| Local only | 11 / 0 / 1 | 8 / 0 / 4 |
| Individual channels removed | 9 / 3 / 0 | 8 / 4 / 0 |
| Shuffled sample rows | 9 / 3 / 0 | 8 / 3 / 1 |

Each count uses three datasets and four metrics, including example AUC. Tolerance is 1e−10. The gain was nonzero in 39/60 fits. Genbase has three ties against the anchor and a small AUC loss against the local control. Across 48 separate block comparisons against the global anchor, V4 wins 32, ties 15 and loses one, versus 25 wins for the V3 correction. See [paired deltas and SDs](comparisons.csv).

**Sparsity and support.** Across all 120 primary fits the lowest exact zero fractions among nonempty rows were 75.00%, 70.00% and 79.99% for A, B and C. The fractions use explicit budgets inspired by the synthetic examples. These apply to effective cores, excluding offsets, mapped features and kernel state. They do not establish overhead savings for the whole model, original feature selection in kernel space or recovery from the penalty alone.

[Simulation results](recovery_summary.csv) cover 25 paired seeds in two panels. V4 scores potentially inactive sample groups with leave-one-out ridge residuals, normalizes sample channels and changes the edge allocation and regularization. Development used seeds 7101–7110. Seeds 9101–9110 are the new replication. All 20 ordering checks passed. A support F1 averaged .9461 in both versions. B support F1 rose from .8701 to .8816 and inactive group F1 in panel (b) rose from .545 to .580. C support F1 fell from .4397 to .4163. Relative prediction error for the same individuals on new features fell in 48/50 cases from 1.238 to 1.083 on average. Predicting zero gives 1, so reliable recovery remains unproven. Matched ridge controls remain competitive. [Edge allocation ablation](recovery_allocation.csv) uses another ten paired seeds to show the tradeoff between support recovery and prediction.

**Label coverage.** [Medical coverage](coverage.csv) includes 52 valid label/split combinations with zero training positives out of 620. These contribute .02777 of the aggregate .05373 label AUC deficit from 1. Pooled AUC over these cases is .664. In a separate [development refit](medical_refit.csv), fitting on the first 80% with fixed hyperparameters and thresholds reduces the count to 38, reaching .95619 label AUC. This run is excluded from the main comparisons.

**Repeated feature vectors.** [Overlap diagnostics](overlap.csv) compare exact raw features with the training subset after suppressing Genbase accessions. Genbase has 206 distinct vectors in 662 rows. On average 99.75 of 132 test rows have a training match. Mean ACC falls from .99249 to .97134 and Macro F1 from .73662 to .59302 when evaluated on only the unmatched rows. This is a conditional assessment on small subsets. The test and training row indices are disjoint. See [dataset caveats](../../protocol/README.md#splits-and-preparation) for Birds and Yeast.

## Efficiency

[Cached inference](cache_speed.csv) freezes the training cosine index and the Weber Gram matrix. On split 1 of main for each dataset, four alternating CPU trials after warm-up compare each batch of 1 and 32 against ordinary V4 scoring. All 12 cases gave identical scores and decisions. Eleven were faster and the median paired speed ratio was 1.24×. Genbase with 32 rows was slightly slower. One-time preparation is reported separately. For high-dimensional Rcv1s2 the cache takes .290 s to prepare and speeds repeated single queries by 10.68×. Changing query batch composition can affect iterative convergence at floating-point tolerance.

[Yeast feature construction](yeast_speed.csv) uses exact middle order statistics in Octave and native median in MATLAB. The Octave median speed ratio over five training sets was 1.39× with identical states. [Per-fit CPU seconds](fits.csv) are descriptive, and the main run spans both equivalent median implementations. Full Yeast fitting can be slower than V3. No full-search acceleration is claimed.

## Reproduce

From the root, [prepare the six datasets](../../README.md#reproduction) or use the prepared V4 archive. Use one BLAS thread to match the Octave 9.4 CPU run.

~~~matlab
setup_mlpc
run_v4('rerun/v4')
refit_medical_v4('rerun/v4')
reproduce_recovery_v4('rerun/v4')
time_cache_v4('rerun/v4')
time_yeast_v4('rerun/v4')
test_refit_v4('v4',1,'rerun/v4')
~~~

~~~bash
python tools/audit_v4.py --directory rerun/v4
python tools/audit_v4.py --summary-only
~~~

The first Python command validates saved scores against raw labels, controls, split indices, thresholds, support counts and V3 historical means. A different numerical backend may select different nonconvex solutions. The second command regenerates the public comparison tables from the released CSVs. Use the no-argument full audit with the V4 distribution containing per-row predictions. Per-row V1–V3 archives are unnecessary for V4.
