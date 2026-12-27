# MLPC V10 evidence

## Protocol and reproducibility

The [new partitions](../../protocol/v10) use NumPy default_rng with seeds 153001–153005, one-based row IDs and 60/20/20 train, validation and test sizes rounded at the 60% and 80% boundaries. Observations recur across holdouts. All comparisons use unrounded means against rounded targets. The original paper permutations and precise definition of AUC remain unknown. ACC is example Jaccard with zero for an empty union. Example AUC assigns zero to undefined rows. Label AUC excludes constant labels. Macro F1 retains all labels. The two AUC readings use identical scores. No test metric is used to switch between methods.

From the root with [prepared datasets](../../README.md#reproduction) run

~~~matlab
setup_mlpc
out=fullfile('rerun','v10');
run_v10(out) % fresh output directory
time_multiview_v10(fullfile(out,'multiview_speed.csv')) % optional
~~~

Individual stages are smoke, benchmark, linear, development, yeast, multiview, joint, penalty and recovery. Use `run_v10(out,'benchmark')` before `run_v10(out,'development')`. The pilot and CPU tests are optional. Evaluation requires Python, NumPy and SciPy.

~~~sh
python tools/audit_v10.py
python tools/audit_v10.py --raw rerun/v10
~~~

The first command uses the public CSVs only and independently regenerates nine summary tables in a temporary directory. The second checks new experiment files and writes recomputed tables to the run directory. For the distributed V10 records use `python tools/audit_v10.py --raw results/v10 --verify` to compare recomputed summaries in isolation. Historical aggregate inputs are the published fit logs. For an independent MATLAB run with a different RNG use `--other-runtime` on a fresh directory. Calculations were tested in GNU Octave 9.4, single-thread BLAS. Static checks targeted MATLAB R2021a. RNG, sparse solvers and BLAS can change results.

## Tables III and IV

The benchmark keeps the [V7 recipes](../v7/README.md) fixed. They use explicit TT budgets, training-derived maps and additional score terms. The (2,2) scores in Table IV overlap the Table III results for the same three datasets and splits. The aggregate uses ten blocks for III and four for IV. Each cell below gives passed means followed by the number of passing split-level comparisons.

| Method and scope | Example AUC | Label AUC |
|---|---:|---:|
| [III](summary.csv), V10 only | 24/24, 118/120 | 23/24, 114/120 |
| III, 50 splits | 24/24, 1187/1200 | 24/24, 1148/1200 |
| [IV](variants.csv), V10 only | 48/48, 234/240 | 48/48, 235/240 |
| IV, 20 splits | 48/48, 949/960 | 48/48, 946/960 |
| [80% refit](extensions_summary.csv), V10 only, III targets | 24/24, 119/120 | 24/24, 117/120 |

| Frozen, 50 splits | ACC | Example AUC | Macro F1 | Micro F1 | Label AUC |
|---|---:|---:|---:|---:|---:|
| Birds | 0.202074 | 0.453033 | 0.404148 | 0.520473 | 0.862119 |
| Emotions | 0.601263 | 0.851315 | 0.695404 | 0.706939 | 0.856282 |
| Genbase | 0.988891 | 0.998095 | 0.726102 | 0.989322 | 0.997933 |
| Medical | 0.788359 | 0.980217 | 0.377820 | 0.806848 | 0.960663 |
| RCV1-s2 | 0.446083 | 0.932441 | 0.352876 | 0.512975 | 0.922865 |
| Yeast | 0.583046 | 0.854215 | 0.511330 | 0.698806 | 0.760183 |

| Frozen, five new splits | ACC | Example AUC | Macro F1 | Micro F1 | Label AUC |
|---|---:|---:|---:|---:|---:|
| Birds | 0.204832 | 0.469205 | 0.411037 | 0.534101 | 0.874634 |
| Emotions | 0.621457 | 0.859986 | 0.708172 | 0.719298 | 0.862669 |
| Genbase | 0.984596 | 0.996713 | 0.719187 | 0.984621 | 0.997213 |
| Medical | 0.783078 | 0.977916 | 0.373057 | 0.799825 | 0.957331 |
| RCV1-s2 | 0.447121 | 0.931508 | 0.366934 | 0.514435 | 0.927027 |
| Yeast | 0.590335 | 0.858196 | 0.509274 | 0.705759 | 0.763711 |

On the new splits the only missed mean is Medical label AUC at .957331 vs .958. In Table IV (2,2) strictly leads the other variants on 3 or 4 of 12 new means and 1 or 2 of 12 pooled means. Target attainment alone cannot identify which penalty is preferable. On Genbase, 502 of 660 new test-row occurrences have exact feature duplicates in training. See the grouped stress test below.

[Unmasked linear ESTF](linear_summary.csv) retains the [V9 protocol](../v9/README.md) and targets the original linear objective. It reaches 24 or 21 of 24 means on the new block. Label AUC misses are Genbase .965716, Medical .895311 and Yeast .676725. The minimum exact zero percentages in active rows of A/B/C are 77.78%, 72.67%, 83.52%. RCV1-s2 uses a training-only shortlist of 1,536 features. The core measurements exclude representation and neighbor storage.

## Deployment refit and rare-label study

For each dataset we froze the recipe, hyperparameters, validation decision rule and any selected local gain before refitting the model on the combined 80%. Test rows are identical to the 60% protocol. For Yeast and RCV1-s2 the recipe needs no validation-selected training parameters. The [development refits](development_fits.csv) improve all 30 dataset-by-metric means relative to the original five-split block when both AUC readings are counted. This comparison was motivated by earlier shortfalls. Repeated holdouts are descriptive. Extra training data and refitting change the protocol.

| Development refit | ACC | Example AUC | Macro F1 | Micro F1 | Label AUC |
|---|---:|---:|---:|---:|---:|
| Birds | 0.225880 | 0.472790 | 0.445701 | 0.568071 | 0.882707 |
| Emotions | 0.627311 | 0.872129 | 0.714189 | 0.725780 | 0.872244 |
| Genbase | 0.988258 | 0.997318 | 0.739614 | 0.989391 | 0.998290 |
| Medical | 0.786888 | 0.981607 | 0.404647 | 0.803508 | 0.960013 |
| RCV1-s2 | 0.452281 | 0.935780 | 0.379360 | 0.520248 | 0.931655 |
| Yeast | 0.599205 | 0.861957 | 0.521963 | 0.712477 | 0.774368 |

The minimum exact-zero percentages across 30 fits in nonempty A/B/C rows are 75.00%, 70.00%, 80.003% for frozen fits and 75.00%, 70.00%, 79.997% after refitting. Project targets of 75%, two thirds and 75% are engineering thresholds. The paper describes within-group sparsity without specifying these literal cutoffs. The projected estimators enforce budgets, so the dense-start study below is needed to assess the penalty itself.

[Yeast smoothing](smoothing_fits.csv) is a separate option. For training prevalence strictly between zero and 4%, a cosine softmax on the second view uses inverse temperature 8. The correction is centered and scaled to .16 label standard deviations on leave-one-out training rows. Validation recalibrates decisions. Historical main validation guided these choices. On V8–V10, label AUC gains .001743 and Macro F1 gains .001539, while ACC and Micro F1 fall .002327 and .002386. This option stays off in both benchmarks.

## Multi-view experiment

[Two-view Yeast](multiview_fits.csv) uses the first 79 and remaining 24 columns, unit row normalization within each view and appended unit biases. Both initializations use ranks 14, 15, 6 with penalties .01, 16 sweeps, five neighbors and the same calibration grid. The additive ridge map uses regularization .5 and residual channels scaled by .1. Ridge initialization improves the five-split ACC, example AUC, Macro F1, Micro F1 and label AUC by .044607, .006730, .067754, .031866 and .077964 over random initialization. Label AUC remains .694403. The TT stores 27,952 core coefficients versus 40,628,000 dense entries, excluding retained training inputs and workspaces. These counts describe representation size. Multi-view within-row zeros differ from the projected single-view model.

[First](multiview_speed_first.csv) and [second](multiview_speed.csv) timing runs each discard a warmup pair and alternate order for four measured pairs on V10 split 1. Cached contractions and batched Weber steps give median old/new CPU ratios 2.257 for training and 9.704 for prediction over the eight pairs. The initial cores, accepted history and final cores match, with maximum score discrepancy 4.45e-16 or less. Timings depend on hardware and load. The experiment compares identical ridge starts and excludes initialization and calibration.

## Figure 3 paired recovery

V10 is a post-fit simulation variant. Stage 1 is the same V9 sparse fit with a 50-sweep cap. Two independent refits hold A, B and the active C mask fixed. For subject i define W_i as the label-by-feature map determined by A, C and B_i+B_global. Stage 2 uses isotropic map ridge and stage 3 penalizes extra contrast energy. The objective is

    SSE + lambda (sum_i ||W_i||² + rho sum_i ||W_i - mean(W)||² + delta ||C||²).

rho is 0 or 10, respectively. The small isotropic stabilizer delta is 1e-7 times the mean edge Gram diagonal with an eps floor. Each lambda equals 0.25 times the mean diagonal of the corresponding dual Gram after whitening. Hadamard products and a reduced dual solve avoid constructing the full Kronecker design. Hyperparameters were chosen using probe results on separate development draws 51001–51014, excluded here. The same candidate and control apply to both V9 penalties and both panels. CSV penalty, lambda and p/q describe stage 1. Compare objectives only within each stage. The refit objectives omit a constant residual. This is a different objective from Eq. 14.

Probe error measures relative population RMSE under fresh isotropic features on the same 39 individuals. The pooled comparator replaces all fitted maps by their average. The permutation comparator reports the square root of the expected squared error over random reassignments of these maps. The optional prediction readout shrinks each estimated map toward its average with gain min(1, sum of reachable label ranks / number of active C coefficients). This gain is based on an upper bound on the fraction of estimable C directions, conditional on A, B and the support. It needs no truth at inference. Its effective codes may be dense. Never attribute the adjusted scores to raw sparse cores, a new-subject task or a proof of identifiability.

Blocks comprise archive (38401–38415 and 45501–45515, figure), fresh (53401–53415, figure), nominal (54401–54410, altered layout) and confirm (56501–56515, figure). Two panels per seed. All 110 pre-confirmation cases informed the optional readout, frozen before running the 30 confirmation cases. All 140 cases exclude the ridge development draws. Panel 0 summarizes both panels. Summary SDs are for seed-averaged paired differences. Columns lower_than_v9 and lower_than_isotropic compare the same metric across stages, so in adjusted_rel_rmse they compare adjusted models. lower_than_permuted uses the matched raw or adjusted stage 3 permutation control.

Run from repository root in MATLAB or Octave

    setup_mlpc; test_recovery_v10; reproduce_recovery_v10(fullfile('rerun','v10'))

Aggregate reruns and check committed results from the shell

    python tools/audit_recovery_v10.py --directory rerun/v10
    python tools/audit_recovery_v10.py --check

Recorded runs use Octave 9.4.0 with a single BLAS thread. The historical V9 comparison expects identical random streams and linear algebra within numerical tolerance.
For a separate MATLAB rerun with a different stream or BLAS, append --other-runtime to the --directory rerun/v10 command. This skips only equality with archived Octave V9 fits and is disallowed on the published directory.

On the exclusive path V9, isotropic and V10 raw probe errors are 1.014674, 0.965503 and 0.930893, with V10 lower in 132 and 113 of the 140 pairs against these controls. The matched ridge V10 mean is 0.930899. Training relative RMSE increased from 0.205283 to 0.340237. The C support F1 of 0.468355 did not change. V10 beats shuffled maps in 138 pairs and pooled in 4. The optional readout is slightly better than pooling (0.920547 vs 0.921733, 130/140), also on untouched confirmation draws (0.923777 vs 0.924812, 27/30). Confirmation raw V10 is 0.934225 vs V9 1.010347 (28/30). These findings do not establish exclusive penalty superiority or exact C recovery.

A constructive test adds a vector in null(X) to all 40 feature coefficients of an active edge. X has 39 rows. Training outputs and sparsity are unchanged, yet the map changes. This demonstrates observational ambiguity even with a known sparse support. The test also checks the dense primal reference, V6 limit, permutation equivariance, mean preservation, exact 3! permutation expectation and unmodified V9 behavior. Independent NumPy recomputation of the 840 raw, pooled, shuffled and adjusted probe errors agreed to absolute error below 5.1e-12.

## Figure 4 matched transfer study

V10 fits a projected TT in each of three modes. Global sets the training-local B rows to zero. Local sets the final B row to zero. Joint learns both. Each uses the same training representation, initialization policy, rank (label count, 10), (2,2) penalties, support budgets, compute cap and validation rule grid. All use the V8 training objective, the V9 contrast gain and the fixed 64-step Weber solver with five neighbors. A purely global fit has no contrast to scale. The local-only arm can learn a shared direction using its local codes.

Dense features are standardized on training rows, clipped at six standard deviations and unit normalized. If the training set has rows with no positive labels, apply tanh before unit normalization. The kernel is exp(gamma times (cosine minus one)). The map uses training centers and a Cholesky factor with diagonal jitter 1e−5. Sparse Genbase uses the V3 association weights, partial length normalization and shared novelty rule for labels with no training positives. The raw intervention removes that last rule only. The methods are extensions of the paper, separate from the original linear solver.

An exploratory comparison of linear, bounded, weighted and kernel maps used only training and validation data from main splits 1–3. The [final pilot](joint_pilot.csv) averaged the five validation metrics equally across those three splits and all three modes. Birds, Emotions and Genbase selected grid rows 4, 5 and 7 in mlpc_joint_v10. Rows 7 and 8 tie on sparse data, where dense gamma has no effect. The choices were frozen before scoring V9 or V10. Pilot and evaluation partitions can reuse observations. Predictions and decision rules never use test labels.

~~~matlab
setup_mlpc
test_joint_v10
out=fullfile('rerun','v10');
pilot_joint_v10(fullfile(out,'joint_pilot.csv')) % optional historical replay
run_joint_v10(out)
run_joint_v10(out,'genbase','grouped')
~~~

~~~sh
python tools/audit_joint_v10.py --directory rerun/v10
python tools/audit_grouped_joint_v10.py --directory rerun/v10
~~~

Use each Python command with --summary-only in place of --directory rerun/v10 to rebuild the summaries from the public CSVs. The raw audits independently recompute the gain, 66-rule validation optimum, score decomposition, cold-label treatment, core supports, code permutations and metrics. The pilot replay reproduced all 216 validation rows byte for byte in Octave 9.4.

| Joint, V10 block | ACC | Example AUC | Macro F1 | Micro F1 | Label AUC |
|---|---:|---:|---:|---:|---:|
| Birds | .247268 | .477036 | .483176 | .596594 | .890638 |
| Emotions | .591821 | .856246 | .695661 | .706098 | .850975 |
| Genbase | .983460 | .997855 | .721386 | .985079 | .996913 |

All 12 Table III means on these three datasets meet the paper thresholds with either AUC on V9, V10 and the ten-split aggregate. Per-split counts are 58/60 and 57/60 on V9 and 58/60 and 58/60 on V10. Among the 90 primary fits, exact zero percentages within active A/B/C rows never fell below 75.00%, 70.00% and 81.26%. These explicit core budgets exclude kernel centers and map storage.

| [Strict joint wins](joint_summary.csv), out of 12 | vs global | vs local | vs both | vs drop | vs pool | vs shuffle |
|---|---:|---:|---:|---:|---:|---:|
| V9 | 8 / 7 | 6 / 5 | 4 / 2 | 5 / 5 | 5 / 4 | 6 / 6 |
| V10 | 7 / 7 | 9 / 8 | 6 / 5 | 6 / 4 | 8 / 6 | 6 / 3 |
| Combined | 8 / 7 | 6 / 5 | 4 / 2 | 4 / 4 | 4 / 4 | 8 / 6 |

Each pair uses example / label AUC. The first two controls are separately fitted. Drop removes local scores. Pool uses the training-mean code where positive neighbors exist. Shuffle reassigns the effective query codes 20 times within a split and averages the resulting metrics. All interventions reuse the joint decision rule. The previous control on V9 only compares to the archived V9 linear transfer method, which the new joint estimator beats on 8/12 or 9/12 means.

The original assignment lowers squared score error against pooling on 29/30 fits and against the average shuffle on 29/30. It wins 573/600 individual reassignment comparisons. Pooling changes at least one decision on all ten Birds and Emotions fits but only two Genbase fits. This is evidence of query dependence. The MSE pattern does not establish consistent superiority on the four paper metrics.

### Genbase stress test without exact feature overlap

The 206 distinct inputs form indivisible groups. Sort groups by decreasing size, breaking ties by first occurrence, and assign each to the currently smallest fold with ties by fold number. Each fold serves once as test, the next as validation and the remaining three as training. Label values do not affect the partition. Sizes are 149, 129, 128, 128 and 128 rows across 1, 51, 50, 51 and 53 groups. This experiment changes the evaluation population and the training fractions. It stays separate from the paper comparisons.

| [Joint estimate](joint_grouped.csv) | ACC | Example AUC | Macro F1 | Micro F1 | Label AUC |
|---|---:|---:|---:|---:|---:|
| Equal fold weights | .947476 | .995252 | .509421 | .952855 | .992438 |
| All 662 out-of-fold predictions | .949198 | .995407 | .674647 | .950413 | — |

The largest group is one input with one active label. The model classifies those 149 rows perfectly, giving Macro F1 of 1/27 under the all-label convention and no valid label AUC. The label AUC mean uses four defined folds. The [out-of-fold analysis](joint_grouped_oof.csv) aggregates per-label counts before computing F1 and retains row weights for ACC and example AUC. It avoids cross-model ranking of label scores. On both aggregation schemes, joint beats both controls on ACC, Macro F1, Micro F1 and MSE. The local-only model has slightly higher example AUC and mean valid-fold label AUC. The grouped experiment is substantially harder than the row-random evaluation on ACC and Micro F1.

## Matched-cost penalty study on the three Table IV datasets

This separate linear study compares (2,2), (2,1), (1,2), (1,1) and a ridge penalty on the same ten splits per dataset. It does not change the main benchmark. It uses 600 independent candidate fits with no hard support mask, post-fit coefficient threshold, auxiliary score or transfer term. Each arm uses the same feature scaling, PCA/ridge warm start, ranks, cap and stopping rule as the V9 unmasked linear recipe. Dense data use 35 sweeps and rank 10 on the sample bond. Genbase uses seven sweeps and rank 6. Every arm uses full label rank. A pair of near-identity orthogonal Cayley rotations with skew scale 0.0005 mixes the two bonds, preserving the starting prediction while avoiding the identity warm start's structural zeros. This matters because the selector majorizers can lock zero entries.

The grid and rotation were fixed after a training and validation pilot on split 1 of the historical main block. For each core j, the reference amount Tj is its (2,2) penalty at the rotated start multiplied by the V9 starting weight. Weights in A/B/C order are (1.5,1.5,1.5) on Birds, (6,6,0.1) on Emotions and (0.5,0.5,0.5) on Genbase. For an arm with starting penalties Rj and homogeneous degree p (two for ridge), take u as the geometric mean of Tj/Rj. Rescale each core by (Tj/(u Rj))^(1/p). These factors have unit product. At each multiplier t in {0.001, 0.03, 0.3, 1}, both regularization weights equal t u. Each core therefore contributes t Tj to the initial objective in every arm. This matches starting costs, not the entire optimization trajectory. The (2,2) reference choice, solver behavior and finite iteration cap may influence the ordering.

Three readouts are reported side by side, using the same candidates and a separate validation-calibrated rule for each candidate.

- **validation** selects the largest mean validation ACC, example AUC, Macro F1 and Micro F1. The existing 66-rule search maximizes the three threshold-dependent terms.
- **screen** maximizes the same utility among candidates with no empty rows and exact within-active-row zeros at least 75%, 2/3 and 75% in A/B/C. If none qualifies it falls back to the first readout and logs infeasibility. These are project engineering thresholds.
- **anchor** fixes t at 1 for all arms. Only the decision thresholds depend on validation labels.

`feasible` and `all_groups` are counts of qualifying fits and fits with all rows retained. The `empty_*` columns report mean empty-row counts. `zero_*` and `min_zero_*` give mean and minimum fractions of exact zeros inside nonempty rows. All-zero cores receive zero support credit. The ridge arm has no paper targets. AUC conventions reuse the same test scores.

~~~matlab
setup_mlpc
test_penalty_v10
out=fullfile('rerun','v10');
run_penalty_v10(out,{'v10','v9'})
support_penalty_v10(out)
~~~

~~~sh
python tools/audit_penalty_v10.py --directory rerun/v10
python tools/audit_penalty_v10.py --summary-only
~~~

The raw audit checks the split memberships, matching initial regularization and loss, objective descent, per-row occupancies, threshold optimality, validation selections, test decisions and reported metrics. The CSV audit rechecks search consistency and regenerates the summary without model fitting. For a single fit call `[p,h,lean,anchor]=mlpc_penalty_v10(X,Y,Q,V,'p22',17)` then `[S,H]=mlpc_infer(p,T)`. Passing [] for both validation inputs gives training-only diagnostics in h and empty pipelines.

### Evidence for within-group sparsity

Every starting core was dense in these runs. At the common reference multiplier t = 1, the measurements on 30 fits per arm are as follows. The percentages average exact within-active-row zero fractions over the fits.

| Penalty | A | B | C | Fits with every row nonzero | Fits meeting all three targets and retaining every row | Fits losing all local B rows |
|---|---:|---:|---:|---:|---:|---:|
| (2,2) | 89.67% | 87.43% | 88.76% | 30 | 29 | 0 |
| (2,1) | 62.82% | 59.89% | 56.51% | 30 | 14 | 0 |
| (1,2) | 91.46% | 86.44% | 94.40% | 0 | 0 | 30 |
| (1,1) | 91.46% | 86.44% | 93.83% | 0 | 0 | 30 |
| Ridge | 0% | 0% | 0% | 30 | 0 | 0 |

All global rows survived. Both degree-one penalties drove every local B row to zero at this strength. Even after unconstrained validation selection, each lost all local B rows in 11/30 fits. By contrast, (2,2) retained every row but achieved the simultaneous targets in only 8/30 validation-selected fits. The corresponding counts at the anchor and with screening were each 29/30. This supports a within-group sparsity advantage at the reference cost. A nonempty local row does not guarantee a meaningful change in the classifier. Under (2,1), very small entries can also reach numerical zero through repeated multiplication.

The sole (2,2) anchor miss was Emotions V10 split 1. Its six-by-six A had ten nonzeros instead of at most nine. A **post hoc, training-only** diagnostic checked multipliers 1, 1.25, 1.5 and 2 across all five arms on all ten Emotions splits. For (2,2) the four simultaneous pass counts were 9, 7, 1 and 0. The failed split reached 77.78% zeros in A at 1.25 and retained all groups. At least one setting was feasible for each Emotions fit under (2,2) and (2,1). None qualified for (1,2), (1,1) or ridge. Increasing regularization did not reliably raise sparsity across all three cores. This sensitivity study has no validation or test scores and does not replace any of the 30 anchor results.

### Predictive comparisons

| Readout | V10 target means out of 48 | Pooled target means out of 48 | Pooled (2,2) strict wins among four out of 12 | Pooled (2,2) wins over ridge out of 12 |
|---|---:|---:|---:|---:|
| Validation | 47 / 44 | 48 / 44 | 7 / 5 | 6 / 5 |
| Screen | 47 / 44 | 48 / 44 | 3 / 2 | 1 / 1 |
| Anchor | 48 / 44 | 48 / 44 | 5 / 5 | 6 / 5 |

Each pair uses example AUC / label AUC. The first V10 shortfall for example AUC was Genbase (1,2) at .994924 against .995. The four pooled label-AUC misses were all Genbase. These data do not establish consistent predictive dominance by (2,2). The advantage is clearer for retaining complete groups while zeroing individual coefficients.

[Candidate logs](penalty_candidates.csv) · [Per-fit scores](penalty_fits.csv) · [Results by arm](penalty_summary.csv) · [Emotions training-only sensitivity](penalty_support.csv)
