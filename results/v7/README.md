# V7 experiments

## Which targets are met?

[Table III](summary.csv) compares each dataset with the [published MLPC row](../../protocol/table_iii.csv). [Table IV](variants.csv) compares every penalty with its [own published means](../../protocol/table_iv.csv). Counts use unrounded results. The two AUC columns represent alternative conventions for the same target.

| Scope | Example AUC convention | Label AUC convention |
|---|---:|---:|
| Table III, first 30 splits | 24/24 | 24/24 |
| Table III, five new splits | 24/24 | 24/24 |
| Table III, all 35 splits | 24/24 | 24/24 |
| Table III, individual split comparisons | 829/840 | 803/840 |
| Table IV, five new splits | 48/48 | 48/48 |
| Table IV, individual split comparisons | 236/240 | 235/240 |

For each [fit](fits.csv), one score matrix and one binary prediction matrix serve every metric. ACC is example Jaccard with empty unions scored zero. Macro F1 includes all labels. Micro F1 pools decisions. Both AUC definitions award half credit to ties. Example AUC assigns zero to rows without a comparable pair. Label AUC excludes constant test columns. The paper's exact indices and AUC aggregation are unavailable.

We use 60% training, 20% validation and 20% test, with [new permutations](../../protocol/v7) from NumPy default_rng seeds 103001 to 103005, separately for each dataset size. The first 30 splits were available during development. The V7 Medical settings were chosen using historical training and validation data before evaluating the new Medical splits. The 30 earlier fits were rebuilt for Medical. The 150 unchanged predictions for the other five datasets were reused. We fitted the 30 new models and separately replayed them from data. The complete runner rebuilds all 210. These are repeated holdouts of the same public samples. Differences and sample SDs are descriptive.

Under label AUC, the seven consecutive five-split blocks meet 23, 23, 23, 24, 22, 24 and 24 targets. Across all 35 runs, Medical label AUC is .95946 ± .01349 against .958 and Yeast is .76081 ± .01147 against .758. Individual passes are 21/35 and 24/35. [Input overlap](overlap.csv) matters for Genbase. An average 99.03 of 132 test rows have exact feature matches in training. Restricting evaluation to unmatched rows gives .96419 ACC and .59287 Macro F1.

## Changes to the Medical model

The underlying sparse ranking tensor train (TT) and its validation shortlist match [V6](../v6/README.md). Other datasets retain their V6 recipes. The [updated readout](../../src/mlpc_tail_v7_adjust.m) uses binary term presence and training labels. It requires no vocabulary names or ICD dictionary.

- For **unseen labels**, fit training label cardinality by ridge regression with a squared cosine kernel on binary rows and ridge .2. Define term evidence by the positive excess co-occurrence count divided by the square root of the product of the smoothed term and label counts. Coverage is the sum of evidence for the top V6 seen class divided by the sum of the best class evidence per term, adding .01 to each sum. Multiply the V6 novelty odds by `(.05 + max(0, predicted_cardinality))^.75 / coverage^.25`, then map back to the V6 score range. Every unseen class still receives the same score within a query. The kernel solve uses quadratic storage and cubic time in the training size and is skipped if all labels are seen.
- For **one or two positives**, discount single-log-lift evidence for words already associated with a known class. Adjust the resulting strength using document rarity, length and maximum TT confidence. Keep the .1 low-score ceiling.
- For **three or more positives**, use squared positive log lift times observed count, scaled by term and label frequencies with exponents .15 and .85. After length and confidence normalization, interpolate low scores toward .3. Apply a monotone compression below .3. Higher scores stay fixed. The validation threshold uses the same grid of 66 rules as V6.

[Matched comparisons](comparisons.csv) reuse the identical TT. For the V6 control, calibrate V6 scores separately. For interventions, replace only the indicated scores and retain the V7 rule. Restoring V6 cold scores or V6 seen scores reduces mean label AUC by .00254 or .00203, respectively. Keeping the model fixed and disabling Weber interpolation reduces ACC by .00518 and Macro F1 by .00446, while increasing example AUC by .00169.

| Medical, all 35 | Matched V6 | V7 | Paired change | Wins / ties / losses |
|---|---:|---:|---:|---:|
| ACC | .78743 | .78936 | +.00193 | 12 / 6 / 17 |
| Example AUC | .98160 | .98055 | −.00105 | 14 / 0 / 21 |
| Macro F1 | .37476 | .37610 | +.00134 | 17 / 3 / 15 |
| Micro F1 | .80689 | .80832 | +.00143 | 11 / 6 / 18 |
| Label AUC | .95489 | .95946 | +.00456 | 28 / 0 / 7 |

On the new five runs, Medical label AUC improves in every pair from .95428 on average to .95864. Macro F1 falls .00881. [Coverage](coverage.csv) reports validation (J) and test (T) separately. Pooling the 94 test label/split cases with no training positive gives .71805 → .74757. In a separate [stress test](cold_stress.csv), remove all training rows carrying any label with one through three positives and evaluate those hidden labels on historical validation rows. The 158 cases decline from .68075 to .67259. The observed novelty improvement does not generalize to all forms of missingness.

The [70 deployment refits](development.csv) reuse the selected recipe and rule and refit on 80% of samples, retaining the test set. Medical reaches .96922 and Yeast .77141 label AUC. These results are excluded from the paper comparison.

## Table IV, sparsity and personalization

The [60 Table IV fits](variant_fits.csv) use Birds, Emotions and Genbase, five new splits and four (p,q) values. The same search spaces, seeds and training budgets are used for each variant. Each is calibrated separately. For Birds and Emotions, the penalty applies to the global anchor and local coefficient estimation. For Genbase it applies to the ranking TT. The 15 fits at (2,2) reproduce the corresponding Table III scores and decisions. Twelve mean comparisons overlap. The (2,2) penalty leads all alternatives strictly in only 2/12 means under either AUC definition.

The minimum fractions of exact zeros pooled over nonempty rows of the 210 main models are 75.00%, 70.00% and 79.99% in A, B and C. These constraints are inspired by Fig. 3. They exclude feature maps, indices and auxiliary scores. In the reconstructed second panel the inactive-group fractions are fixed at 40%, 20% and 0%. B inactive-row F1 is .56667. Matching group counts by construction leaves uncertainty about their actual positions.

The [Fig. 4 study](personal_summary.csv) independently fits joint, global and local models on all six datasets. It uses the first V2 linear candidate, identical seed, label rank equal to the number of labels, sample rank 10, (2,2) penalty, validation calibration, five neighbors and 64 Weber iterations. This isolates a shared linear estimator from the extra benchmark scoring components. For the joint model, we also zero local coefficients, replace them with the training mean or randomly reassign test coefficients 20 times, keeping the decision rule fixed. Test labels are used only after fitting.

- Across 90 fits, 60 fixed interventions and 600 permutations, the joint fit beats shuffled assignments on 18/24 means under either AUC convention. With example AUC it beats global on 10/24 and local on 10/24, with one tie against local. It beats both on 7/24, including 2/12 on the three Fig. 4 datasets. With label AUC the joint fit beats both on 10/24.
- [Variation of effective coefficient maps](personal_activity.csv) is the square root of pooled centered energy divided by total energy, including the global path. It ranges from .08529 to .41817. Correct matching improves ACC on five datasets, including +.06811 on Emotions and +.06422 on Yeast. The findings support sample-dependent predictions. The paper's uniform ordering of the component models was not reproduced.

## Reconstructing C

The [synthetic study](recovery_summary.csv) retains the known budgets and shared admissible feature pattern of V6. Based on overlaps between estimated A columns, it projects each response on overlapping directions within a learned sample cluster. Residual energy ranks candidate groups. Marginal evidence preserves coverage, with a common-group weight of 2.5 and a relative floor of .04. The initial ridge scale increases from .25 to 1. The same restricted ESTF objective runs for 50 sweeps. True factors are used only for evaluation after alignment.

Pilot seeds 31601–31640 are excluded. The [70 historical cases](../v6/README.md#sparse-recovery) and 20 new cases (32901–32910, two panels) are paired with V6, a marginal-only control and the matched ridge penalty. Permutations are counted once. Probe error is effective-map relative RMSE for new features of the same individuals, with a zero-map value of 1.

| 90 paired cases | V6 | V7 | V7 without conditioning |
|---|---:|---:|---:|
| A support F1 | .94639 | .94639 | .94639 |
| B support F1 | .87892 | .88069 | .87806 |
| C support F1 | .45102 | .45200 | .45276 |
| C magnitude AUC | .63723 | .63779 | .63841 |
| Probe relative RMSE | 1.06903 | 1.04554 | 1.05760 |
| Training relative RMSE | .04977 | .06676 | .06378 |

C support F1 improves in 33 pairs, ties in 30 and decreases in 27. The previous 70 cases alone change from .45505 to .45499. On the new 20, C F1 improves from .43692 to .44154 and probe error from 1.02553 to .99484. The marginal-only control has slightly higher pooled C F1. The matched V7 ridge control gives .45166 C F1 and 1.04561 probe error. Exact recovery and a clear exclusive-penalty advantage remain unconfirmed.

The optional [fixed-support projection](projection_summary.csv) uses the 20 new cases plus 20 additional cases (34301–34310). For each penalty, it freezes A, B and the actual C support and uses a second ridge objective as in [V6](../v6/README.md#optional-fixed-support-experiment). After exclusive initialization, probe error improves from 1.01502 to .96412 in the mean, with 28/40 improvements. C F1 stays .44462. Training error rises from .06169 to .55120. The final ridge-initialized probe error is .96413. Compare objectives only within a stage.

## Efficiency and reproduction

[Timings](speed.csv) compare cached V7 inference with and without the optional Weber MEX, using two splits per dataset, four batch sizes and seven alternating warmed CPU measurements per configuration. Median speedup over 48 ratios is 1.83×, ranging from .96× to 5.60×. Forty-six ratios exceed 1. All scores, local codes and decisions match exactly here. Training and compilation are excluded. The native loop supports real doubles with at most 128 queries, 16 neighbors and rank 128. Other batches use MATLAB. Yeast L1 acceleration was held fixed across timing arms. These are Octave 9.4 single-threaded OpenBLAS results. Native MATLAB was checked statically only.

Run from the repository root after [preparing the datasets](../../README.md#reproduction).

~~~matlab
setup_mlpc
test_v7
test_personal_v7
test_recovery_v7
test_projection_v6
test_weber_v7
out = fullfile('rerun','v7');
run_v7(out)
test_refit_v7('v7',1:5,out)
run_variants_v7(out)
refit_development_v7(out)
stress_cold_v7(fullfile(out,'cold_stress.csv'))
run_personal_v7(out)
test_personal_v7('birds',1,out)
reproduce_recovery_v7(out)
run_projection_v7(fullfile(out,'projection.csv'));
~~~

~~~sh
python tools/audit_v7.py --directory rerun/v7 --refits
python tools/audit_variants_v7.py --directory rerun/v7
python tools/audit_personal_v7.py --directory rerun/v7
python tools/audit_projection_v7.py --directory rerun/v7
~~~

To reproduce the timing comparison with a configured compiler, run `build_yeast_mex()`, `build_weber_v7()` and `time_v7(fullfile(out,'speed.csv'))` after setup. Use `compile_v7(p,true,true)` for a fixed 64 updates per query.

For public CSVs only, run the four Python commands above without `--directory rerun/v7`. Replace `--refits` by `--summary-only` in the first command and add `--summary-only` to the second. For the recovery summary run `setup_mlpc; summarize_recovery_v7('results/v7')`. Full prediction and calibration audits require the raw data and the generated prediction records.
