# MLPC V3 · reproducible experiments

The numerical targets come from [Table III](../../protocol/table_iii.csv) of Lin et al. (ICDM 2023). V3 is an extension with explicitly constrained TT cores. The [original solver](../../src/mlpc_fit.m) and the [V2 study](../v2/README.md) are available for comparison.

## Main estimates

The [summary](summary.csv) lists per-split scores, sample standard deviations, paper values and deltas. All four metrics for a split use the same scores and decisions. The published means are used only for post-run comparisons. Fit rows are the first 60%, validation runs through 80%, and the remaining rows are test examples. Validation selects parameters and thresholds. The primary estimates never retrain on validation labels.

| Block | Permutations | Using example AUC | Using label AUC |
|---|---|---:|---:|
| main | V1 seeds 17–21 | 24/24 | 21/24 |
| extra | V2 seeds 20261227–20261231 | 24/24 | 22/24 |
| fresh | PCG64 seeds 50001–50005 | 24/24 | 22/24 |

Each entry counts five-run means at least as high as the printed MLPC column. The three blocks use the same datasets and may overlap. Earlier results informed development. The fresh block applies the same recipes to five new permutations. No external generalization or significance test is implied. Neither exact split indices nor the AUC aggregation convention were available from the article. ACC is example Jaccard. Example AUC compares labels within each sample, assigning zero to samples without pairs. Label AUC averages over columns with both classes. Ties receive half credit. [Metric definitions and data caveats](../../protocol/README.md) include the empty Birds rows, suppressed Genbase identifier and Yeast cardinality discrepancy.

## Which estimator is used

The [entry point](../../experiments/fit_v3.m) applies a fixed dataset-to-recipe mapping across all three blocks. The rank and adaptive estimators extend the V2 model in different ways. The comparison across datasets therefore describes a family of configurations. No choice between the four metrics occurs at test time.

- **Birds and Emotions** use the adaptive residual estimator. A global-only fit is chosen from the [same six configurations](../../experiments/mlpc_shortlist.m) as V2. The global TT contraction and threshold rule are preserved. The new local subproblem fits residuals in a column-normalized learned label basis. It uses a sparse sample core and intercept channels, a restricted class of local predictors. Candidate residual targets blend each training residual with 0%, 50% or 100% of a leave-self-out mean over up to 20 neighbors weighted by cubed positive cosine. Inference retains five-neighbor Weber interpolation. The validation regression slope is halved and clipped to [0, 0.2]. Selection includes the unchanged global predictor, preferring positive gain on a tie within 1e-12. The solver uses up to 50 local updates. The rank in the sample direction is the next multiple of ten at least L+1.
- **Genbase and Medical** use training-only token-label associations, optional partial vector normalization and a leave-one-out ridge estimate with the training feature weights held fixed. Completely unseen labels share a bounded novelty score. Their identity cannot be learned from missing positives. The selected joint estimator has a sparse TT plus an inference offset. The vocabulary-based experiment below is separate.
- **Yeast** splits the 103 inputs after column 79, uses two separately normalized Laplace kernels with weights .7 and .3, and starts from a correlation-smoothed ridge fit. This partition and the [rank shortlist](../../experiments/rank_shortlist_v3.m) are experimental choices. Tiled, symmetric distance evaluation saves temporary work. Full kernel factorization is still cubic in the number of training examples.
- **Rcv1s2** retains V2's single sparse candidate. The main and extra CSVs reuse V2 results, checked by refitting. The [fresh block](rcv_fresh.csv) was newly trained.

All models retain the exact-zero budgets described in V2. The smallest zero proportions across 90 primary fits, aggregating over nonempty rows of each effective core, are 75.00%, 70.00% and 80.44% for A, B and C. These budgets are adapted from synthetic targets. They do not show that the penalty alone identifies the correct entries. For kernel designs C acts on transformed features.

## What the comparisons support

### Personalization

The [paired comparisons](comparisons.csv) cover the three Fig. 4 datasets. For Genbase the integration experiment is separate from the primary rank experiment. V2 joint, global and local controls each select independently from the same candidates. V3 also checks a fixed local gain of .15 with .5 graph smoothing. Each difference is calculated on matched test rows. An absolute difference of 1e-10 or less counts as a tie.

| Five-split block | V2 joint wins vs global | Adaptive vs global, win/tie/loss | Adaptive vs local, win/tie/loss | Nonzero adaptive gain |
|---|---:|---:|---:|---:|
| main | 4 | 7/0/5 | 9/0/3 | 9/15 |
| extra | 4 | 7/4/1 | 8/0/4 | 11/15 |
| fresh | 3 | 4/7/1 | 11/0/1 | 11/15 |

Many changes are smaller than .001. In 14 of 45 comparisons at the fit level, adaptive selection retained only the global model. The shuffled AUC columns use 20 permutations of the training-local rows, with the global row preserved. Results do not support uniform superiority of the joint model. Do not interpret structural zeros produced by a disabled local component as feature-selection evidence.

### Label-wise ranking

[Rank fits](../../experiments/run_rank_v3.m) have two candidates and one to five TT sweeps. The 60% rows in the joint CSVs define the primary results. Each separate 80% deployment run reuses the chosen hyperparameters and exact thresholds while refitting the representation on train plus validation. Global-only rank controls are included for main and extra. These experiments use early stopping budgets and do not claim convergence.

| Label AUC | Paper | Main | Extra | Fresh | 15-run mean |
|---|---:|---:|---:|---:|---:|
| Genbase | .995 | .99384 | .99892 | .99922 | .99732 |
| Medical | .958 | .92472 | .94329 | .91728 | .92843 |
| Yeast | .758 | .74020 | .74875 | .74183 | .74360 |

[Medical terms](terms.csv), [training coverage](terms_coverage.csv) and [soft alignment](alignment.csv) use the hand-written V2 dictionary as **external supervision**. The dictionary's row indices follow the original ARFF tokens. Some token groups co-occur more frequently with a different label than their names suggest. The alignment experiment computes term-to-label cosine scores on training rows, weights nearby groups more highly and alternately normalizes rows and columns for up to 500 sweeps. It changes only the external prior, keeping the order and values of all targets intact. Token and confidence coefficients are .1 and .03. Threshold calibration uses validation data. Label AUC is .97282, .96861 and .97645 respectively. This exploratory diagnostic was developed after inspecting training associations and prior experiments. It is excluded from the primary table. It has no clinical interpretation.

### Synthetic support

The [recovery summary](recovery_summary.csv) pairs V2 and V3 by seed. The new edge estimator pools normalized response energy and occupancy over inferred sample groups. It allocates support to channels within each group and refits the masked regression. It receives no true positions. The sparsity budgets and shared-mask assumption remain explicit priors. Scoring uses the aligned latent components.

Without a positional prior, C support F1 improves from .4410 to .4859 in Fig. 3(a) and .2894 to .3692 in (b). Relative prediction error on new probes changes from 1.123 to 1.172 in (a) and 1.088 to 1.018 in (b). The ordered alternative, a permutation test and a simulator with perturbed support are included. All eight regime means for C improve and 35 of 40 paired comparisons improve. Some seeds are reused across regimes. The 20 permutation pairs give identical aligned cores. Matched ridge has very similar support F1, so the gain is primarily evidence for the mask estimator. Exact feature recovery remains unresolved.

### Efficiency and numerical checks

The [paired benchmark](speed.csv) times inference on prepared features and threshold calibration for the same fitted V1/V2 models. One warm-up precedes four alternating trials. Over 11 cases the median combined speed ratio is 1.77×. Calibration alone improves 4.54× and prediction alone 1.08×. Eight of 11 prediction-only cases improve. The benchmark excludes fitting, preprocessing and file access. It cannot establish a speedup of the full V3 search. [All 910 archived validation candidates](speed_candidates.csv) produce identical rules and metrics after batching.

## Reproduce

Run from the repository root after [data preparation](../../README.md#reproduction). The private archive includes the prepared matrices. It is possible to rebuild the comparison tables using just the public CSVs.

```matlab
setup_mlpc
[p,h] = fit_v3('emotions',1,'fresh');
d = load('data/emotions.mat','X');
[scores,H] = predict_v3(p,d.X(1:3,:)); % Interface example only
reproduce_v3('rerun/v3')
```

```bash
python tools/summarize_v3.py
python tools/summarize_v3.py rerun/v3
python tools/audit_joint.py --directory rerun/v3
python tools/audit_rank.py --directory rerun/v3
python tools/audit_terms_v3.py --directory rerun/v3
```

With the saved predictions, replace `rerun/v3` by `results/v3`. In MATLAB or Octave use `test_refit_v3('fresh',1:5)` to check fresh refits. Main and extra refit checks use the corresponding V2 Rcv1s2 prediction archives. To regenerate the V2 calibration equivalence table use `time_v3('rerun/v3','results/v2')` with the saved V2 validation matrices. For reproducibility use a single BLAS thread. The measured environment was GNU Octave 9.4.0. MATLAB compatibility was checked statically only.
