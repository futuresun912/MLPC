# MLPC V2 experiments

This is a constrained extension of the [original implementation](../../README.md). The paper's MLPC column is the numerical reference for Table III. All tables use the same per-split model for all metrics. Files in this directory distinguish prediction quality, zeros and recovery of the correct locations.

## Estimator and selection

[mlpc_sparse_fit.m](../../src/mlpc_sparse_fit.m) optimizes Eq. 14 within a restricted family. It keeps the TT prediction, the global last row in B, A and B row penalties, C slice penalties and the five-neighbor Weber rule. Training uses a ridge warm start, residual directions, projected updates with backtracking and product-preserving balancing. The constrained solution may differ from the unconstrained minimizer. For joint fits the ranks are L and 10.

- A reserves the strongest surviving entry per nonempty row and caps the total number of entries at one quarter of the active-row capacity. Individual rows can have different densities.
- Each B row, including the global row, keeps at most three entries.
- Each ordinary feature in C uses one global and at most one local channel. Routing maximizes absolute correlation with a normalized residual projection on training data. This packs ten blocks into two during updates. The intercept has its own 25% limit. Large C matrices remain sparse when computing the Weber Gram matrix.
- The saved zero fractions count exact floating-point zeros, with no cutoff. `zero_*` includes empty rows, `empty_*` measures their frequency and `within_*` excludes them from the denominator. C refers to the retained design, including the bias, with a row for each transformed feature in kernel models. Parameter counts exclude the neighbor lookup features, kernel maps and working memory.

The [preprocessing and metrics](../../protocol/README.md) are shared with V1. Main splits are V1's five 60/20/20 partitions. A second set uses [fixed permutations](../../protocol/extra) from NumPy PCG64, seeds 20261227 through 20261231. The additional partitions use the same examples and may overlap. They test sensitivity to the split. The main benchmark was available during method development. Neither set is an independent external validation cohort.

[run_sparse_benchmark.m](../../experiments/run_sparse_benchmark.m) fixes the exact candidate lists. All preprocessing, routing and model fitting use training rows. Validation chooses one of 66 frequency-dependent decision rules per candidate by ACC + Macro F1 + Micro F1. The model score is (ACC + example AUC + Macro F1 + Micro F1 + 2 × label AUC) / 6. Undefined macro label AUC falls back to example AUC for selection. The first maximum wins. No training-plus-validation refit takes place. Printed reference values are read only by the summary tool.

| Track | Eligible inputs |
|---|---|
| linear | Original feature representation after preprocessing, no novelty fallback |
| sparse | Linear candidates plus optional training-only Nyström features for dense inputs, Laplace features on Yeast, or a bounded novelty fallback for labels absent in sparse training rows on Genbase and Medical |
| terms | Separate Medical diagnostic with a hand-written token-to-code prior. This adds external supervision. It is excluded from both tracks above. |

Map 3 uses the full training Laplace kernel, centered targets and a correlation-smoothed warm start. Its kernel factorization has cubic training cost in the number of examples. The novelty rule uses a common score for unseen labels based on training token rarity, bounded by 1/(N+2). Rcv1s2 has one candidate and still calibrates thresholds on validation rows. Caps range from 2 to 40 sweeps, including 4 on Rcv1s2. All 60 primary fits reached their budgets. This search is smaller than the paper's grid.

## Evidence and limits

1. [Table III](summary.csv) gives five split values, sample SD, unrounded mean, reference and gap. ACC is example Jaccard with empty union scored zero. Example AUC averages within-row positive-negative comparisons and assigns zero to rows with no pairs. Ties earn half credit. Macro label AUC omits constant columns. The exact aggregation in the article is unspecified. The main and extra tracks each exceed 24/24 printed MLPC means with example AUC and 21/24 with label AUC. The 24 means also exceed the largest [printed competitor means](../../protocol/baselines_iii.csv) under the former convention. On Genbase the main example AUC exceeds Lasso by only 0.00042, within publication rounding. The eight competitors were not rerun. Differences across protocols do not establish statistical superiority.
2. [Table IV](variants.csv) compares the four p,q combinations on Birds, Emotions and Genbase to their own [published means](../../protocol/table_iv.csv). Of the 48 comparisons, 12 are also in Table III. V2 sparse clears 48/48 using example AUC and 44/48 using label AUC. The linear track clears 47/48 with example AUC. The p=q=2 variant leads the other three in 4/12 comparisons. We cannot infer a uniformly preferred penalty.
3. [Integration](comparisons.csv) uses the same candidates and independent validation selection for each variant. The sparse joint model has 4 wins and 1 tie against global-only, 9 wins against local-only, and 5 wins and 3 ties against matched constrained ridge. Ties use 1e-10. It beats both single components in 3/12 cells. The independently retuned [original solver](integration.csv) has 10, 6 and 7 wins, respectively. These experiments differ from the fixed settings in V1. [Removing or shuffling local terms after fitting](local_interventions.csv) tests another question. Removing them slightly improves mean AUC on all three datasets. Shuffling reduces it on Birds. The shrinkage diagnostic learns its coefficient from validation rows only. No intervention changes the primary predictions.
4. [Synthetic recovery](recovery.csv) follows the Fig. 3 reconstruction in [run_synthetic.m](../../experiments/run_synthetic.m). The published 75%, approximately 67% and 75% refer to generated structure. The estimator adds these approximate budgets as constraints. The integer layout in panel (a) has 72.73% actual zeros in the true A. Panel (b) targets 40%, 20% and 0% fully inactive groups. In the ordered experiment these rates are enforced and inactive A and B membership F1 reaches 1.0. The estimator uses structure from the figure including nearby blocks and a common feature mask. It learns locations from X and Y. Scoring aligns components using the truth only after fitting. All 20 ordered fits reached 250 sweeps. A ridge control with the same masks recovers similar supports. Count agreement cannot establish a causal effect of exclusive regularization.
5. [Permutation stress](recovery_stress.csv) shows that ordered recovery is sensitive to rearranging labels and samples. The [order-free alternative](order_free.csv) replaces adjacency with subspace and pointwise scores. Across seeds 501–505 it gives matching support results before and after permutation. Its support F1 for A/B/C averages .957/.925/.504 in (a) and .957/.900/.277 in (b). Inactive B membership F1 falls to .675. The feature core is weakly identified. With 39 observations and 40 features there are null directions and global/local offsets can compensate. These reconstructions do not establish exact latent recovery.
6. [Long runs](convergence.csv) repeat the winning configurations on the three ablation datasets with a cap of 1000 and relative tolerance 1e-4. All 15 objectives are nonincreasing. Eleven reach tolerance and four reach the cap. These runs never replace the early-stopped predictions. The V1 [unconstrained sweep](../sparsity.csv) isolates the sparsity effect at the Fig. 5 ranks. The V2 constrained ridge control has the same zero budgets.
7. [CPU timings](timing.csv) cover preprocessing, ten training sweeps, calibration and inference on split 1. For each dataset discard one warm-up, then take the median of four alternating trials per solver. Ranks, penalties and iteration budgets match. The feasible sets differ. These are comparisons to this project's original solver only. Rcv1s2 is omitted due to dense V1 working memory. The results vary by dataset and machine.

## Verification

From the repository root after preparing the data, run the following in MATLAB or Octave.

```matlab
setup_mlpc
test_sparse
reproduce_sparse('rerun/v2')
test_sparse_refit('rerun/v2','protocol')
test_sparse_refit('rerun/v2/extra','protocol/extra')
```

Then run the following in a shell with NumPy and SciPy. Use `results/v2` in place of `rerun/v2` when checking the private archive directly. The public CSV tables alone are sufficient for the first command.

```bash
python tools/summarize_sparse.py rerun/v2
python tools/audit_sparse.py --directory rerun/v2
python tools/audit_sparse.py --directory rerun/v2/extra --protocol protocol/extra
for variant in global local ridge p21 p12 p11
do
    python tools/audit_sparse.py --partial --directory "rerun/v2/predictions/$variant"
done
```

The two main audits each cover 185 validation candidates, 30 partitions and 65 prediction records including the optional terms diagnostic. Six controls cover another 540 validation candidates and 180 records on three datasets. Refitting 60 selected sparse models under GNU Octave 9.4.0 with single-thread OpenBLAS reproduced all scores exactly, along with binary decisions and per-row support sizes. Differences in SVD and BLAS can affect trajectories elsewhere. The prediction archives contain split indices, validation scores, predicted test scores, component scores, decisions, rule, objective and row occupancies. They stay outside Git along with the feature matrices.
