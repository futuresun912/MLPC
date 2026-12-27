# MLPC V9 experiments

V9 separates three questions. The frozen V7 pipelines measure the extended benchmark. The original linear (2,2) objective checks whether fitted cores become sparse without masks. A third experiment uses projected transfer training to study personalized inference. No score or threshold is chosen by comparing test metrics across these methods.

## Reproduction

From the repository root prepare the six datasets using the instructions in the main README. Use a fresh output folder after changing data, options or code. No compiled extension is required for the numerical experiments. The optional Yeast distance kernel was enabled for benchmark timing. To run everything except the timing study in MATLAB or Octave, use the following commands.

~~~matlab
setup_mlpc
run_v9()
~~~

~~~sh
python tools/audit_v9.py --raw rerun/v9
~~~

To check the public CSVs without a full refit use `python tools/audit_v9.py` and separately `setup_mlpc; summarize_recovery_v9('results/v9')`. The Python command regenerates the prediction summaries in a temporary folder, compares them to the published values, and checks timing records. The individual commands below provide smaller runs. Use `run_v9(out,stage)` with smoke, benchmark, linear, personal, yeast or recovery as the stage string.

Interpretation of the benchmark depends on the split protocol and metric definitions. The paper's exact permutations and interpretation of AUC were unavailable. Test observations overlap across holdouts. Accuracy uses mean example Jaccard with empty unions scored zero. Undefined example AUC is zero, label AUC excludes constant labels, and macro F1 includes every label. The two AUC columns use the same predictions. Comparisons use unrounded means against published rounded numbers.

## Frozen V7 estimators on V9

The six Table III datasets and three Table IV datasets use the same recipes as V7 and V8. The only changes are the five V9 partitions and the extension of the audit to cover them. The stored permutation columns use one-based indices, with NumPy default_rng seeds 136001–136005, rounded 60% training and 80% cumulative training plus validation sizes. All 45 test index sets per dataset are distinct. They reuse observations, so the pooled summaries are descriptive. Table IV contains 15 splits per dataset and penalty pair across V7, V8 and V9. Its (2,2) results overlap the corresponding Table III results on those datasets.

For replication from the repository root after preparing data, we used Octave 9.4.0 with one OpenBLAS thread, and compiled only the optional Yeast MEX. CPU timings reflect concurrent experiments.

~~~matlab
setup_mlpc
build_yeast_mex()
test_yeast_mex
out=fullfile('rerun','v9');
names={'birds','emotions','genbase','medical','yeast','rcv1s2'};
run_v7(out,names,'v9')
run_variants_v7(out,names(1:3),1:5,'v9')
~~~

~~~sh
python tools/audit_holdout_v8.py --block v9 --directory rerun/v9
python tools/audit_holdout_v8.py --block v9 --summary-only
~~~

The first command audits 90 MAT files and reads earlier per-fit CSVs from results/v7 and results/v8. The second regenerates summary.csv and variants.csv directly from the published protocols and CSVs. Without --block the audit defaults to V8. The V8 CSV replay matched both previous summaries byte for byte.

Genbase has 206 distinct input vectors among 662 rows. Of 660 V9 test-row occurrences, 477 (72.27%) match an input vector from that split’s training partition. Restricting the same predictions to the 183 unmatched occurrences gives split means of .959672 ACC, .994977 example AUC, .599436 Macro F1, .968605 Micro F1 and .993474 label AUC. All five fall short of the published full-test targets before rounding. This is a sensitivity analysis with no refitting. The raw audit prints this diagnostic.

For all 15 new matched (2,2) pairs, scores, predictions, core widths and per-row occupancy counts matched exactly. In the order (2,2), (2,1), (1,2), (1,1), the strict Table IV wins are 8/0/0/4 by example AUC and 6/1/1/4 by label AUC on V9. Pooled over 15 splits they change to 0/9/2/1 and 0/9/1/2. The new five splits favor (2,2) more often, but the pooled results do not establish general superiority. Each count uses 12 dataset–metric combinations and compares the four variant means directly.

| Frozen approach | Example AUC, means and splits | Label AUC, means and splits |
|---|---:|---:|
| III, V9 | 24/24 and 120/120 | 23/24 and 115/120 |
| III, all 45 | 24/24 and 1069/1080 | 24/24 and 1034/1080 |
| IV, V9 | 48/48 and 239/240 | 48/48 and 236/240 |
| IV, all 15 | 48/48 and 715/720 | 48/48 and 711/720 |

The only fresh mean miss is Yeast label AUC at .756318 ± .014238 (2/5) against .758. On the same five new splits Medical reaches .959045 ± .009765 (4/5) against .958. The respective 45-split results are .759791 ± .011195 (28/45) and .961033 ± .013436 (29/45). Minimum zero percentages within nonempty rows for A/B/C are 75.00%, 70.00%, 80.003% on the 30 main V9 fits and 75.00%, 70.00%, 79.988% across all 270. These explicit budgets exclude the cost of auxiliary models and feature maps. The V9 summaries from raw checks were byte-identical to the CSV-only replay.

## Yeast deployment diagnostic

For each V8 and V9 partition, fit the same Yeast model again on the original training and validation rows together (80%). Use the existing refit_development_v7 routine to retain the recipe, per-label thresholds and empty-row decision rule calibrated before refitting. The strict fit uses 1450 training examples, the refit uses 1934 development examples and both score the same 483 test examples. These ten paired comparisons are separate from Tables III and IV. This follow-up was motivated by the observed Yeast label AUC results. Its partitions overlap, so the paired changes are descriptive.

~~~matlab
setup_mlpc
build_yeast_mex()
run_yeast_refit_v9()
~~~

~~~sh
python tools/audit_yeast_refit_v9.py --directory rerun/v9/yeast
python tools/audit_yeast_refit_v9.py --summary-only
~~~

The default MATLAB call also produces the strict reference fits. We used run_yeast_refit_v9(out,true) with the existing ten V8 and V9 strict MAT files in out/predictions. The raw audit checks each strict prediction against its published metrics and support ratios. It then checks development and test membership, frozen calibration, decisions and active-row sparsity, and recomputes the five comparison metrics. The CSV-only command reads results/v8/fits.csv, results/v9/fits.csv and results/v9/yeast_refits.csv.

| Metric | Strict 60%, 10 splits | Development 80%, 10 splits | Mean change |
|---|---:|---:|---:|
| ACC | .582798 | .590305 | +.007507 |
| Example AUC | .853972 | .857869 | +.003897 |
| Macro F1 | .509349 | .522822 | +.013473 |
| Micro F1 | .698765 | .704789 | +.006025 |
| Label AUC | .756220 | .766191 | +.009972 |

Each metric improves on every split. V8 label AUC rises from .756122 to .764462 (2/5 to 5/5 clearing .758). V9 rises from .756318 to .767920 (2/5 to 4/5). In aggregate the pass count rises from 4/10 to 9/10. The remaining shortfall is V9 split 1 at .750545. The minimum within-active-row zero percentages for A/B/C over the refits are 75.00%, 70.00% and 79.997%. Paired changes use unrounded metrics. The deployment summary regenerated byte for byte from the published CSVs.

## Linear (2,2) ESTF without explicit masks

GNU Octave 9.4.0, Linux x86-64, one OpenBLAS thread. Commands from the MLPC root with all six public datasets in data. The two blocks were run sequentially with the same recipe. No MATLAB runtime check.

```matlab
setup_mlpc
test_linear_v9
run_linear_v9(fullfile('rerun','v9'))
```

```sh
OPENBLAS_NUM_THREADS=1 python tools/audit_linear_v9.py --directory rerun/v9
python tools/audit_linear_v9.py --summary-only
```

The runs use the existing random row permutations, 60% training, 20% validation for the 66 calibration rules, and 20% test. No validation refit. Historical main split 1 training/validation pilots informed the recipe before the V9 and V8 runs. The row splits reuse observations, both across blocks and with historical pilot data. They are not independent datasets. Genbase has many exact feature duplicates.

The estimator calls unmodified mlpc_fit with squared row L1 penalties in every core, p=q=2, joint mode, unrotated ridge/PCA initialization, local scale .25, seed 16+j, tolerance 1e-4, full label rank and fixed 64-step Weber prediction (k=5). No masks, support projection, side head, or second-stage model. A/B/C are exact zero fractions within nonempty label/sample/feature rows. Completely empty rows are counted separately. The repository targets of .75, 2/3 and .75 are engineering checks, not numeric Table III targets.

- Dense inputs use training standard deviations multiplied by ten, the existing +/-6 clip after rescaling, and bias .1. Warm ridge 2.5, rank 10 for the second bond, cap 35 iterations. Starting lambda1/lambda2 are .1/6 for up to eight labels and 1.5/1.5 otherwise. The training-only support search can try more penalty pairs if the first fit misses the zero budget.
- Sparse inputs use the usual row L2 normalization and bias .1. Warm ridge .25, second rank 6, cap 7 iterations and initial penalties .5/.5. The wider RCV1-s2 fit uses rank 4, cap 3, penalties 1/1. It selects 1,536 of 47,236 raw columns for C using only training X and Y. The ranking is the largest over labels of the sum of feature values on positive training examples divided by the square root of one plus label count. All columns remain available to cosine search. Unselected columns are excluded from the sparsity denominator.
- Budgeted early iterates are not convergence guarantees. CPU time includes candidate search, validation and prediction but excludes disk I/O, test metric calculation and audit. Runtime depends on machine load.
- Generated MAT records are under rerun/v9/linear/. Python independently replays permutations, train-only screens, support occupancy, selected search log, monotonic objectives, threshold application, decisions, all test metrics and score decomposition. It does not refit the model or reoptimize the calibration threshold. test_linear_v9 verifies exact identity to mlpc_fit, invariance of all three cores to validation changes and calibration on small dense, sparse and wide fixtures.
- Columns ending in minus_common report the change when using the joint model versus ignoring only its sample-specific score at inference, with the same weights and threshold. These effects are mixed and small. A separately trained global-only ablation would answer a different question.

### Measured results
All 60 training runs met the engineering support budgets with the first pair of penalties, and no active-core rows were entirely zero. No parameter choices were changed between V9 and V8. Relative to the Table III means, both blocks reached 24/24 dataset-metric means using example AUC. With label AUC both reached 21/24, missing Genbase, Medical and Yeast. The public comparison columns use sample standard deviations over five splits.

| Block | Dataset | ACC | Example AUC | Macro | Micro | Label AUC | Mean local ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| v9 | birds | 0.164558 | 0.415819 | 0.325830 | 0.422951 | 0.818471 | 0.007248 |
| v9 | emotions | 0.562521 | 0.848221 | 0.677367 | 0.692761 | 0.842967 | 0.005052 |
| v9 | genbase | 0.984343 | 0.996133 | 0.681170 | 0.984952 | 0.970227 | 0.006629 |
| v9 | medical | 0.785153 | 0.975092 | 0.388349 | 0.807211 | 0.914549 | 0.009158 |
| v9 | rcv1s2 | 0.436564 | 0.936842 | 0.350259 | 0.511852 | 0.896336 | 0.016309 |
| v9 | yeast | 0.524237 | 0.829549 | 0.454258 | 0.654242 | 0.682696 | 0.008373 |
| v8 | birds | 0.146404 | 0.404882 | 0.288014 | 0.395831 | 0.814370 | 0.007812 |
| v8 | emotions | 0.531261 | 0.829118 | 0.655783 | 0.663246 | 0.831173 | 0.005110 |
| v8 | genbase | 0.986111 | 0.996861 | 0.745000 | 0.986257 | 0.968439 | 0.008134 |
| v8 | medical | 0.782143 | 0.975115 | 0.381975 | 0.806065 | 0.911472 | 0.009894 |
| v8 | rcv1s2 | 0.436271 | 0.934450 | 0.343384 | 0.510631 | 0.895744 | 0.017491 |
| v8 | yeast | 0.509047 | 0.818949 | 0.450305 | 0.641610 | 0.678846 | 0.008124 |

- v9 reached 114/120 split-metric values and took 67.63 CPU seconds. Minimum exact within-active A, B, C zero fractions were 0.785714, 0.726604, 0.839069.
- v8 reached 113/120 split-metric values and took 80.90 CPU seconds. Minimum exact within-active A, B, C zero fractions were 0.785714, 0.726604, 0.837025.

After the full audit and byte-identical summary regeneration, test_linear_v9('rerun/v9',{'v9','v8'},1) passed 12 deterministic refits (split 1 of both blocks, all six datasets). This included fresh calibration, objective, training-screen, per-row occupancy, score and decision replay. The guard that awards zero credit to a completely zero core affects none of these 60 records. All have nonempty rows in all three cores.

## Calibrating the personalized component

Use `[p,h]=mlpc_personal_v9(X,Y,Q,V,opt)` followed by `[S,H,parts]=mlpc_infer(p,T)`. The first call takes training and validation pairs. T contains only query features. This is an optional extension of the projected V8 transfer model. In the matched experiment all three modes use the first linear entry in mlpc_shortlist, seed 16 plus the split index, r2 of 10, transfer weight .35, positive cosine weights on five neighbors and 64 Weber iterations.

For each query write U for the global score, L for the Weber local score and M for the local prediction with the training-mean code. Set M and L to zero when no positive neighbor exists. Fit one shared scalar on validation rows. With D = L − M, R = V − U − M, minimize

`||R − g D||² + 0.1 ||D||² (g − 1)²` over `0 ≤ g ≤ 1.5`.

The solution clips `(<D,R>/||D||² + 0.1)/1.1` to the interval, with g = 1 at negligible energy. The score is U + M + g D. A global-only fit has g = 1. A local-only fit has U = 0 and estimates its own pooled code from the training set. Both joint and local fits use the same procedure. The original tensors are unchanged, and calibrated query codes need not be sparse. The same grid of 66 decision rules is applied after fitting each gain. No test labels enter this step. A historical V8 validation-only pilot on the smaller datasets motivated fitting the gain instead of using a fixed reduction.

The experiment scores validation and test features in one call and caches the resulting components. Fixed iterations have no batch-dependent stopping. Rows with the v8_ prefix use the matching unscaled estimator and its original rule on the **same split**, including when the block is V9. The drop intervention keeps only U. Pool replaces the query code by the training mean at nonisolated rows. Both interventions keep the joint rule. Columns fit_gain, fit_before, fit_after and fit_quality describe the calibrated parent model for all its rows. Changed counts decision rows differing from that calibrated parent. Positive benefit means an improvement, including lower MSE. MSE is a secondary squared score error, not a paper endpoint.

~~~matlab
setup_mlpc
folder=fullfile('rerun','v9','personal');
cache_personal_v9(folder)
score_personal_v9(folder)
replay_personal_v9(folder)
~~~

~~~sh
python tools/audit_personal_v9.py --directory rerun/v9
python tools/audit_personal_v9.py --summary-only
~~~

The raw audit independently checks the scalar, losses, threshold application, test predictions and all 90 overlapping unscaled V8 metric vectors. Use replay_personal_v9 for direct refits of split 1 on all six datasets. Run the two cache steps in a fresh folder after any code change. Cache entries already on disk are reused.

| Block | Global | Local | Both | Prior joint | Drop | Pool | MSE wins vs prior |
|---|---:|---:|---:|---:|---:|---:|---:|
| v8 | 19 / 19 | 16 / 14 | 14 / 13 | 16 / 14 | 18 / 17 | 17 / 17 | 27/30 |
| v9 | 17 / 16 | 15 / 16 | 13 / 13 | 10 / 10 | 19 / 19 | 19 / 19 | 26/30 |
| all10 | 18 / 17 | 15 / 15 | 12 / 11 | 14 / 12 | 18 / 18 | 18 / 18 | 53/60 |

Each result cell before MSE counts strict wins by the joint estimator on 24 dataset-metric means with example / label AUC. Both requires a win over each independently fitted component. MSE wins are counted per fit. The score-error improvement does not transfer uniformly to threshold or ranking metrics.

## Inference cost

~~~matlab
setup_mlpc
build_weber_v7()
time_personal_v9()
time_packed_v9()
~~~

The optional MEX uses tiles of at most 128 queries for the fixed-iteration solver. Adaptive stopping on large batches continues to use the portable loop. The compiled linear inference handle also packs the sparse tensor using the V5 plan. Rebuild after changing a model. The ordinary path requires no compiler.

The [tile timings](weber_speed.csv) compare end-to-end mlpc_infer calls on split 1 of V9. Each dataset has four alternating-order CPU time comparisons with one BLAS thread. The median ratio across 24 comparisons is 1.94, with 21 faster calls. Individual dataset medians are 2.86 for Birds, 3.32 for Emotions, 2.75 for Genbase, 1.47 for Medical, 1.59 for Yeast and 0.88 for RCV1-s2. All scores and decisions agreed in the measured runs.

[RCV1-s2 with packing](packed_speed.csv) compares the packed native handle to portable inference on the same fitted scores. For 1, 32 and 1,200 queries the median ratios are 5.23, 1.68 and 1.40 across four paired runs each. Maximum score difference was zero. The one-time 0.758 CPU seconds to prepare the packed handle is excluded. The timing study ran alongside other workloads, so the ratios are descriptive and do not establish a training speedup or compare to the authors' implementation.

## Figure 3 recovery and identifiability

From the MLPC repository root, run in MATLAB or Octave

```matlab
setup_mlpc
test_recovery_v9
reproduce_recovery_v9(fullfile('rerun','v9'))
% or revalidate and summarize the committed CSVs without refitting
summarize_recovery_v9(fullfile('results','v9'))
```

run_recovery_v9 retains V8's learned A and B initialization, eligibility and conditional reliability scores, within-group ordering by correlation, scale-4 initial ridge, fixed mask, 33-edge upper bound, order-free fitting and 50-sweep cap. It replaces the mandatory route rule with marginal coverage of observed sample rows. A candidate receives a bonus of .25 times its share of normalized latent squared response in previously uncovered rows, with a floor .1 in the denominator. An inferred common path reaches every row. A local path reaches its own inferred group only. Additional channels may still receive reliability credit but receive no extra bonus for reaching already-covered rows. This does not imply a guaranteed rise in design rank versus a different estimator.

The heuristic was developed on seeds 41501–41520, disjoint from all evaluation draws. In the pilot, allocator variants were screened with a proxy for grouped F1 under random shuffling of B columns within learned groups using the V8 endpoint alignment. It favored relaxing mandatory routes. We retained a moderate coverage bonus as a compromise to limit lost directions. This proxy was used for development only. Every evaluation uses an independent fit, estimated endpoints and ordinary F1 aligned after fitting. Figures reconstruct the support layout, not the authors' original draws.

V8 and V9 are paired by seed, panel, layout and penalty. The historical archive has 60 seeds, including five nominal perturbations and five stress seeds. The 15 new figure seeds are 45501–45515. Each contributes both panels. Count ordered stress cases once. Panel 0 in the summary combines both panels. SD of paired differences is over independent seeds after averaging those panels, not over independent simulations of each panel. NaN in the V8 column indicates unavailable historical diagnostics. New paired V8 and V9 both include rank diagnostics. Permutation references are conditional descriptive measures, not tests of significance.

diagnose_recovery_v9 keeps full C support F1 as the primary measure. B_group_lift subtracts the analytic expectation after permuting C slices within equal fitted B nonzero patterns, endpoints and alignment held fixed. B_group_permuted_sd is the conditional SD of that shuffle, computed from the squared norm of the doubly centered intersection matrix. Neither quantity changes the fitted model. Permutations need not preserve responses. C_exposed_f1 is secondary. Zero true endpoint columns in panel 2 expose only 17/32 of the figure-layout true edges per feature, and the full F1 denominator still includes all of them.

For conditional rank use the candidate support union across feature slices, permitting all 40 coefficients for any edge present in at least one fitted slice. Fix fitted A and B. Since 39-by-40 Gaussian X has full row rank almost surely, a free feature vector can produce arbitrary scalars over its reachable samples. Per sample, take the rank of reached A columns, then sum over samples. Each redundant edge may individually be deleted with a refit on remaining candidates without losing attainable training predictions. This does not imply simultaneous removal, unchanged penalties, unchanged fresh-feature predictions or identifiability of the true support. The unit test checks the rank and deletion counts against an explicit design with dependent A columns and common-row cancellation. It checks permutation variance by full enumeration.

The V9 smoke test and MATLAB static lint passed in Octave 9.4 / MISS_HIT. No proprietary MATLAB verification. MATLAB and Octave random streams may differ by runtime. The archived paired results use Octave.

### Observed means using exclusive regularization

| Comparison | V8 | V9 | Paired SD across seeds |
|---|---:|---:|---:|
| C support F1 historical 120 | .471821 | .476141 | .023399 |
| C support F1 new 30 | .473846 | .474872 | .034630 |
| C support F1 all 150 | .472226 | .475887 | .025791 |
| C magnitude AUC | .651796 | .654727 | .018053 |
| Probe relative RMSE | 1.027498 | 1.017846 | .032233 |
| Training relative RMSE | .101838 | .198018 | .058547 |
| A support F1 | .946947 | .946889 | .006373 |
| B support F1 | .875333 | .872240 | .017072 |
| C F1 after a random within-group permutation, expectation | .460603 | .470022 | .015782 |
| C F1 lift over that expectation | .011623 | .005865 | .023666 |

V9 won 45 C F1 pairs, lost 31 and tied 74. The observed +.003661 mean lift is modest relative to seed variability. The new subset alone has seven wins, seven losses and 16 ties. The matched ridge C F1 .475895 is almost identical to exclusive. V9's panel 2 lift over random within-group permutation is .000252. Mean candidate rank across the 150 exclusive cases is 228.77 of 1320 free coefficients. On average 30.6 of 33 edges can each be deleted separately under the fixed endpoint rank calculation. For the 30 new cases, conditional rank falls from 257.20 to 233.13 and individual redundancy rises from 29.07 to 30.40. The estimated gain is consistent with better placement of groups alongside substantial remaining ambiguity within them. Probe RMSE is still above the unit error of a zero-predicting model overall. Keep V9 experimental and retain V8 as an available alternative.

The 20 stress permutation pairs retained identical factors and objective trajectories. The full run and CSV re-audit passed. An independent Python check matched 138 reported deltas and paired SDs against the raw fit records. All eight recovery*.csv outputs are in results/v9. The paired archival files are read unchanged from results/v8. Four MATLAB experiment files and tests/test_recovery_v9.m are new.
