# MLPC V8 experiments

## Frozen V7 estimators on new V8 partitions

The Table III and IV extension uses the V7 estimators, unchanged, with five new 60/20/20 holdouts. Each protocol/v8 file stores one-based permutations in columns with NumPy default_rng seeds 117001 through 117005. Every dataset has 40 distinct test sets across all eight blocks, with overlapping observations. Summaries are descriptive. Only training and validation enter model selection. Results include no deployment refits.

Run from the repository root after preparing data. The optional build_yeast_mex() was enabled in our run.

~~~matlab
setup_mlpc
out=fullfile('rerun','v8');
names={'birds','emotions','genbase','medical','yeast','rcv1s2'};
run_v7(out,names,'v8')
run_variants_v7(out,names(1:3),1:5,'v8')
~~~

~~~sh
python tools/audit_holdout_v8.py --directory rerun/v8
python tools/audit_holdout_v8.py --summary-only
~~~

The first command checks new predictions from 90 MAT files and pools their recalculated metrics with public V7 per-fit CSVs. The second recomputes summaries from checked-in CSVs only. For the 15 new overlaps, (2,2) and the main predictor have identical scores, decisions and core support ratios. Table IV and III share 12 mean cells. Thresholds use unrounded means.

| Table | Example AUC | Label AUC |
|---|---:|---:|
| III, five new splits | 24/24 means, 120/120 per split | 23/24 means, 116/120 per split |
| III, all 40 | 24/24 means, 949/960 per split | 24/24 means, 919/960 per split |
| IV, five new splits | 48/48 means, 240/240 per split | 48/48 means, 240/240 per split |
| IV, all 10 | 48/48 means, 476/480 per split | 48/48 means, 475/480 per split |

Yeast label AUC is .75612 on the new five splits against .758, the sole fresh mean miss. The all-40 mean is .76023 ± .01090 (26/40). Medical reaches .97406 on the new five and .96128 ± .01390 over 40 (25/40). The minimum within-active-row zero fractions across the 240 main fits are 75%, 70%, 79.99% for A, B, C under explicit budgets. AUC conventions use the same predictions. The pooled variant means strictly favor (2,2), (2,1), (1,2), (1,1) in 0, 7, 3 and 1 cells using example AUC, and 2, 5, 3 and 1 cells using label AUC. Each has one additional tie. This controlled extension of the V7 benchmark does not establish general superiority of (2,2).


| Published mean targets | Example AUC | Label AUC | Individual comparisons, example / label |
|---|---:|---:|---:|
| [Table III](summary.csv), new five | 24/24 | 23/24 | 120/120 and 116/120 |
| Table III, all 40 | 24/24 | 24/24 | 949/960 and 919/960 |
| [Table IV](variants.csv), new five | 48/48 | 48/48 | 240/240 and 240/240 |
| Table IV, ten | 48/48 | 48/48 | 476/480 and 475/480 |

The only new mean miss is Yeast label AUC (.75612 against .758). Pooled Yeast and Medical reach .76023 and .96128. Their respective split pass counts are 26/40 and 25/40. Genbase has substantial duplicate feature vectors across partitions, as documented in the [V7 audit](../v7/README.md). Minimum exact zero fractions in active rows across 240 fits are 75.00%, 70.00% and 79.99% for A, B and C. These are explicit core constraints. Feature maps, indices and auxiliary scores are outside that denominator. The extended Table IV scoring method gives (2,2) strict wins on 0/12 or 2/12 pooled means under example or label AUC. The isolated linear study below uses a different representation.

## Joint and component fits

The extension changes how the linear model learns sample coefficients. Let F(D) be the matrix of TT scores on training features using sample codes D plus the last (global) B row. Set P to the positive cosine neighbor average over five other training rows, with the same epsilon floor as the Weber initializer. No positive similarity gives a zero row. Fit

`(1-t) ||Y-F(B_local)||²_F + t ||Y-F(P B_local)||²_F + the original core penalties`.

The added term approximates the first interpolation step. It excludes self edges, but the tensor factors still use the full training set. The two designs share A, B and C. The optimizer applies the transpose of the stacked design in the B step and accumulates both paths for the C gradient. It retains the support projections and checks descent. At prediction time the full 64-step Weber solver is unchanged. The global-only arm is algebraically invariant to t.

[Historical validation](transfer_validation.csv) on the original first three partitions of the five smaller datasets gives joint validation means .67028, .67574, .67209 and .66766 for t = 0, .35, .65 and .85. We use .35 on all six datasets and all modes. The pilot uses the default adaptive Weber stopping criterion. Matched comparisons use the same fixed iteration count, first linear recipe, initialization and validation calibration as V7. There is no per-test-metric model selection. The extension is separate from the benchmark because it modifies the paper objective.

[Paired means](personal_summary.csv) and [individual results](personal.csv) use 180 independently fitted models, 120 fixed interventions and 1,200 permutations on 60 dataset/split pairs. In each cell below, the first count uses example AUC, the second uses label AUC. Each denominator is 24. Strict improvements count once per dataset and metric. Both requires improvement over the two independently refitted arms. Drop disables local effects, pool replaces local codes by their training average, and random reassigns query codes. These three interventions keep the joint decision rule frozen. Average 20 permutations within each split before aggregating.

| Block | Global | Local | Both | Drop | Pool | Random |
|---|---:|---:|---:|---:|---:|---:|
| v7 | 15 / 18 | 17 / 15 | 10 / 13 | 15 / 16 | 12 / 13 | 21 / 22 |
| v8 | 15 / 15 | 13 / 12 | 9 / 9 | 14 / 15 | 15 / 15 | 20 / 21 |
| all10 | 15 / 18 | 16 / 16 | 9 / 13 | 17 / 18 | 15 / 16 | 21 / 22 |

On the same five V7 partitions the old counts against both were 7 / 10. The new joint model directly beats the previous joint model on 20 of 24 with example AUC and 19 of 24 with label AUC. For the [new zero-transfer controls](baseline.csv) it wins on 15 of 24 with example AUC and 15 of 24 with label AUC. Across ten partitions it wins on 16 of 24 with example AUC and 16 of 24 with label AUC. On the three Fig. 4 datasets alone it beats both components on 4 of 12 pooled means with example AUC and 7 of 12 with label AUC. This supports query-specific variation without reproducing a uniform ordering of all three models.

~~~matlab
setup_mlpc
out=fullfile('rerun','v8');
test_personal_v8
validate_transfer_v8(fullfile(out,'transfer_validation.csv'))
run_personal_v8(out)
run_baseline_v8(out)
~~~

~~~sh
python tools/audit_personal_v8.py --directory rerun/v8
python tools/audit_personal_v8.py --summary-only
~~~

## Isolating the effect of the penalty

Run from the repository root after preparing data.

~~~matlab
setup_mlpc
out = fullfile('rerun','v8');
run_penalty_v8(out)
test_penalty_v8(out)
~~~

For a single in-memory fit, use `[p,trace]=mlpc_penalty_v8(X,Y,Q,V,[2 2],17)` followed by `[S,H]=mlpc_infer(p,T)`. Here `Q,V` are validation features and labels, and `T` contains query features only. Replace `[2 2]` by `[2 1]`, `[1 2]`, `[1 1]` or `'ridge'`. The short `test_penalty_v8` command checks numerical invariants without a full experiment.

In the isolated study, all five arms use the linear joint tensor train from `mlpc_fit`, without hard support masks, auxiliary prediction heads, or dataset-specific scoring. The ordinary ridge arm is an extra quadratic control. Each uses the same training data, validation calibration, neighbor geometry (five neighbors, 64 Weber updates), ranks (L, 10) and iteration budget (at most 36 sweeps, relative tolerance 1e-4). We run Birds, Emotions and Genbase on the five V7 and five V8 splits. The linear model has a different feature map and readout from the extended Table IV benchmark. These studies isolate different questions.

The usual identity initialization can force permanent zeros under the fixed-selector majorization for the nonconvex penalties. We apply seeded orthogonal reflections to both latent indices of the ridge warm start and compensate on the adjoining cores. This preserves the effective initial predictor, while removing the zeros introduced by the identity basis. The penalty itself depends on the basis.

Let R_A, R_B, R_C be the unweighted penalty values and g their geometric mean. For a degree-p penalty, multiply each core i by (g/R_i)^(1/p). Use p=2 for ridge. These factors multiply to one, so predictions are unchanged. Set both regularization weights to ρ ||Y||²_F / (3g). Then each arm starts with the same loss and the same total regularizer at each ρ in {0.001, 0.01, 0.1, 1}. Select the highest validation average of ACC, example AUC, Macro F1 and Micro F1 after the usual 66-rule decision calibration. Ties select the first ratio. No test labels enter training, preprocessing, selection or calibration. Equal initial costs do not imply equal gradients or a global optimum. This controlled grid differs from the paper's full hyperparameter search.

[Candidates](penalty_candidates.csv) record 600 objectives and validation scores, with a selected flag. [Selected fits](penalty_fits.csv) contain 150 test evaluations and [means](penalty_summary.csv) report separate and pooled blocks. The `empty` columns are fractions of all-zero rows. The `zero` columns are fractions of zero entries among active rows, measured after dividing each active row by its maximum absolute entry. Zeros are counted in floating point with no threshold, including potential underflow in the nonconvex updates. The `density` columns average ||z||₁² / (width × ||z||₂²) over active rows. Smaller density indicates more concentrated coefficients. All B statistics include its global row. Repeated splits share examples.

| Mean of 30 validation-selected fits | A zeros within active rows | B zeros within active rows | C zeros within active rows | All-zero B rows |
|---|---:|---:|---:|---:|
| (2,2) | 47.62% | 49.87% | 14.60% | 0.00% |
| (2,1) | 49.02% | 55.81% | 13.41% | 0.00% |
| (1,2) | 42.18% | 46.09% | 33.25% | 38.35% |
| (1,1) | 49.78% | 60.61% | 36.79% | 36.17% |
| Ridge | 0.00% | 0.00% | 0.00% | 0.00% |

With no support constraints, (2,2) produces within-group zeros and retains all groups. Increasing ρ from 0.001 to 1 increases the average (2,2) zero fractions from 0.88%, 6.85% and 0.22% to 81.50%, 88.65% and 41.23%, respectively. Under (1,1), 16 of 30 selected fits eliminate at least one B row. No selected fit eliminates an A or C row. These observations support within-group competition and the potential for additional group removal with p=1. The hard budgets in the extended model remain separate from this effect.

Against the published Table IV targets, these linear fits attain 48/48 pooled means with example AUC and 44/48 with label AUC, missing all four Genbase label AUCs. The V7 block gives 48/48 and 44/48. The V8 block gives 45/48 and 44/48, including three example AUC misses on Emotions. Over ten splits, (2,2) is the strict best among the four penalties in only 2/12 or 3/12 comparisons and outperforms ridge in 6/12 or 5/12. The objective is nonincreasing for every trajectory. 596 of 600 runs reach the 36-sweep limit. These comparisons apply to this optimization budget and do not establish converged or universal superiority.

### Sensitivity to optimization time

After the full study, run `run_penalty_v8_long(out)` followed by `test_penalty_v8_long(out)`. The [paired comparison](penalty_long.csv) keeps each of the 150 validation-selected initial cost ratios fixed. Each condition starts from the same ridge initialization. The short run repeats the selected 36-sweep fit and matches archived scores and decisions. The long run allows 144 sweeps at the same relative tolerance and must reproduce the entire early objective trajectory. Each condition recalibrates the decision rule on validation rows. No penalty ratio is reselected. The saved CPU times cover preprocessing, one fit and validation, excluding test inference, the original grid search and file I/O. Short and long runs alternate order by arm, block and split. These are paired single-threaded Octave measurements, one timed fit per condition.

Allowing 144 sweeps decreases the regularized objective in all 150 pairs (median reduction 23.99%). 131 reach the higher cap. The median paired fit-plus-validation CPU time ratio is 3.51×. The longer fit improves validation quality in 34 cases, ties in 18 and decreases it in 98. Mean test changes across all arms are −0.000065 ACC, −0.000852 example AUC, +0.000158 Macro F1, −0.001801 Micro F1 and −0.003167 label AUC. For (2,2), mean within-group zeros rise to 57.80%, 53.87% and 22.72%. The same 48/48 or 44/48 pooled Table IV means clear the published targets, but (2,2) leads in just 1/12 or 2/12 comparisons. The optimization benefit does not consistently transfer to prediction.


## Fig. 3 synthetic support and prediction

V8 fits the same order-free A and B initialization and the same constrained ESTF objective as V7. For each candidate C connection from an estimated label direction to a learned sample group, the allocator now combines marginal and conditional powers by a geometric mean. Conditioning uses ridge regression on other directions with overlapping estimated label loadings. A reliability factor discounts low energy, high graph degree and a lack of corroborating activity among those neighbors. Group coverage now requires at least 20% normalized marginal power (strict inequality). Additional channels receive diminishing weight. The initial dual ridge scale increases from 1 to 4. See [the allocation routine](../../experiments/run_recovery_v8.m) for constants developed on the 40 excluded pilot seeds 31601–31640. No true masks, endpoints or fitted-to-true alignments enter initialization or fitting. The nonzero budgets, shared admissible feature mask and 50-sweep cap remain fixed. The reconstructed simulations impose structural assumptions. The authors' original samples are unavailable.

[Summary](recovery_summary.csv) pairs both estimators on 90 historical cases and 30 fresh cases (38401–38415, two panels each). The historical group includes the perturbed nominal layout and five order stress seeds. Each stress seed counts once after matching the permuted and original fits exactly. Panel 0 pools the panels. V7 historical records are read from the repository. 'plain' disables graph reliability only on fresh cases, leaving coverage, discounting, residual conditioning and ridge unchanged. The ridge control uses a matched squared-Frobenius penalty throughout. Different panels of one seed are not independent.

[Diagnostic](recovery_exposure.csv) uses the final aligned supports, with A and B aligned separately by the same absolute-cosine assignment as before. C never participates in the assignment. An edge is exposed when both the true A column and the true sample column including the global component are nonzero. This is necessary but insufficient for identifying its coefficient. C_exposed_f1 restricts *both* supports to those entries. C_support_f1 retains every entry including unexposed coefficients. For the repeated-mask second panel, only 17/32 true nonzeros per feature can affect the response. B_permuted_f1 and B_group_permuted_f1 are exact average C F1 when randomizing fitted C slices on the B axis either across all channels or within channels with identical fitted B activity masks, holding the endpoints and their alignment fixed. These reference values indicate whether the gain comes from individual-channel localization or just assigning groups.

~~~matlab
setup_mlpc
test_recovery_v8
reproduce_recovery_v8(fullfile('rerun','v8'))
% CSV-only check, regenerating the summary from the published tables
summarize_recovery_v8(fullfile('results','v8'))
~~~

| 120 pairs | V7 | V8 | V8 matched ridge |
|---|---:|---:|---:|
| A support F1 | .94868 | .94818 | .94818 |
| B support F1 | .88263 | .88266 | .88266 |
| C support F1 | .45464 | .47182 | .47182 |
| C magnitude AUC | .63961 | .65118 | .65118 |
| Probe relative RMSE | 1.05340 | 1.02435 | 1.02434 |
| Training relative RMSE | .06794 | .10134 | .10135 |

C support F1 improves in 68, ties in 28 and declines in 24 paired cases. The two panels change from .51797 to .53389 and .39132 to .40975. Historical C F1 rises from .45200 to .47080. Fresh C F1 rises from .46256 to .47487, versus .47077 without reliability weighting. Probe relative RMSE improves on 97/120 cases including 27/30 fresh ones, although the mean remains above the zero predictor's 1. The cost is higher training error. Exposed-entry C F1 is .53339. Full C F1 is .47182 versus .24409 for unrestricted channel permutation and .46223 within activity groups. The small gap within groups and near tie with ridge support improved group assignment without demonstrating individual-channel recovery or a decisive exclusive-penalty advantage.


### Fixed-support refit

The [two-stage diagnostic](projection_summary.csv) freezes the fitted A, B and actual C support, then applies the separate V6 prediction-space ridge criterion. It covers 30 new recovery cases and 30 additional cases (40101–40115 on both panels). For exclusive initialization, the probe relative RMSE goes from 1.02322 to .97059 (42/60 improve). Training error rises from .10491 to .54410. C support F1 is unchanged at .47795. Ridge initialization also ends at .97059. Compare objective values within each stage only. Use `run_projection_v8(fullfile(out,'projection.csv'))` after setup, followed by `python tools/audit_projection_v8.py --directory rerun/v8`. Omit the directory to check public CSVs.

## Training speed

The optional MEX computes the proximal step of the squared row l1 norm in tiles of 32 rows. It bypasses full-size masks and threshold search arrays. It only applies to dense real double updates with (2,2) and explicit opt-in. The MATLAB fallback remains the default. [Training timings](train_speed.csv) use the linear joint transfer model on split 1 of block V8, one warm-up and three alternating CPU time pairs for each dataset. The median ratio is 1.05× across 18 pairs, with 11 faster and range 0.64×–1.52×. Objectives, fitted supports, query scores and decisions matched exactly here. No consistent speedup is guaranteed. Timings exclude preprocessing, calibration, test prediction and compilation. The V7 inference acceleration is a separate experiment.

~~~matlab
setup_mlpc
build_prox_v8()
time_prox_v8(fullfile('rerun','v8','train_speed.csv'))
~~~

All experiments used Octave 9.4 and single-threaded OpenBLAS. Results depend on platform, random generator and data order. MATLAB was checked with a static R2021a parser only.
