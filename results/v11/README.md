# MLPC V11 experiments

## Evaluation protocol

The five [new permutations](../../protocol/v11) use NumPy default_rng seeds 170001 through 170005 with one-based indices. Training ends at round(.6 n) and validation at round(.8 n). Test sets differ across all 55 partitions of a dataset but reuse examples. Earlier data informed development. Full averages are descriptive, and the five new splits are reported separately. The paper's original row indices and exact AUC convention are unknown.

ACC is mean example Jaccard with zero for empty unions. Example AUC assigns zero to undefined rows. Label AUC excludes constant labels. Macro F1 includes every label. Both AUC columns use identical scores and decisions. Unrounded means are tested against the published rounded numbers. Each cell below gives the count of passing means and of individual metric comparisons across splits. Table IV overlaps Table III for (2,2) on three datasets.

| Evaluation | Example AUC | Label AUC |
|---|---:|---:|
| [III, extended](summary.csv), new five | 24/24, 114/120 | 23/24, 110/120 |
| III, extended, 55 | 24/24, 1301/1320 | 24/24, 1258/1320 |
| [IV, extended](variants.csv), new five | 48/48, 231/240 | 48/48, 228/240 |
| IV, extended, 25 | 48/48, 1180/1200 | 48/48, 1174/1200 |
| [III targets, 80% refit](development_summary.csv), new five | 24/24, 115/120 | 24/24, 112/120 |
| III targets, 80% refit, ten | 24/24, 234/240 | 24/24, 229/240 |

| Fixed extended model, 55 splits | ACC | Example AUC | Macro F1 | Micro F1 | Label AUC |
|---|---:|---:|---:|---:|---:|
| Birds | 0.203446 | 0.453661 | 0.404509 | 0.522786 | 0.859309 |
| Emotions | 0.599055 | 0.850640 | 0.694273 | 0.705934 | 0.855282 |
| Genbase | 0.988671 | 0.998130 | 0.725587 | 0.988868 | 0.997944 |
| Medical | 0.789456 | 0.980419 | 0.376702 | 0.808028 | 0.960384 |
| RCV1-s2 | 0.447275 | 0.932568 | 0.352237 | 0.513675 | 0.922991 |
| Yeast | 0.584140 | 0.854509 | 0.511581 | 0.699694 | 0.760455 |

| Fixed extended model, new five | ACC | Example AUC | Macro F1 | Micro F1 | Label AUC |
|---|---:|---:|---:|---:|---:|
| Birds | 0.217158 | 0.459944 | 0.408127 | 0.545923 | 0.831214 |
| Emotions | 0.576975 | 0.843898 | 0.682958 | 0.695876 | 0.845283 |
| Genbase | 0.986465 | 0.998482 | 0.720437 | 0.984330 | 0.998053 |
| Medical | 0.800425 | 0.982438 | 0.365524 | 0.819824 | 0.957595 |
| RCV1-s2 | 0.459194 | 0.933835 | 0.345848 | 0.520679 | 0.924248 |
| Yeast | 0.595078 | 0.857443 | 0.514098 | 0.708573 | 0.763167 |

| Development refit, new five | ACC | Example AUC | Macro F1 | Micro F1 | Label AUC |
|---|---:|---:|---:|---:|---:|
| Birds | 0.227468 | 0.467859 | 0.430265 | 0.561086 | 0.862616 |
| Emotions | 0.589748 | 0.850845 | 0.694025 | 0.707330 | 0.849224 |
| Genbase | 0.987222 | 0.998368 | 0.728797 | 0.984974 | 0.998205 |
| Medical | 0.808503 | 0.987735 | 0.389634 | 0.831599 | 0.968658 |
| RCV1-s2 | 0.465141 | 0.935495 | 0.365244 | 0.530099 | 0.929885 |
| Yeast | 0.602226 | 0.862443 | 0.527372 | 0.713906 | 0.771540 |

The [fixed benchmark](fits.csv) reuses the V7 recipes. On the new splits the only missed mean is Medical label AUC .957595 vs .958. In Genbase, 490 of 660 test-row occurrences have exact feature matches in training. See the group-disjoint test below. In [Table IV](variant_fits.csv), (2,2) strictly leads all three alternatives on 3/12 or 4/12 metrics over 25 splits. The [linear model](linear_summary.csv) reaches 24/24 or 21/24 new means. Its three label-AUC misses are Genbase, Medical and Yeast. On RCV1-s2 the linear method uses 1,536 training-selected features for the core and all features for search.

[Development refits](development_fits.csv) merge the original training and validation rows only after the model settings, decision rule and any local gain have been selected. Refit every dataset without testing which model to use. On the five new splits, 29/30 means improve when counting both AUC definitions. Genbase example AUC falls .000114. Over V10 and V11, all 30 means improve. This is a change in sample size and training protocol.

| Minimum exact zeros within nonempty rows, 30 new fits | A | B | C |
|---|---:|---:|---:|
| Linear | 77.78% | 72.70% | 83.07% |
| Extended | 75.00% | 70.00% | 79.994% |
| Development refit | 75.00% | 70.00% | 80.003% |

The project targets of 75%, two thirds and 75% are engineering thresholds. Counts exclude extra feature maps, stored inputs and auxiliary terms. Explicit budgets are a property of the extended algorithm. The matched experiment starting from dense cores provides separate evidence about the penalty.

## Run and verify

Use [prepared data](../../README.md#reproduction) at the repository root. The public audit and synthetic smoke tests work without the datasets.

~~~matlab
setup_mlpc
out=fullfile('rerun','v11');
run_v11(out,'smoke')
run_v11(out) % all stages except timing
test_pipeline_v11(out) % compare split 1 to the stored predictions and refits
~~~

The individual stages are smoke, benchmark, linear, refit, joint, penalty and recovery. Run benchmark before refit. The optional timing stage compiles the native kernels. Compilers and acceleration are optional for all other stages. For the Yeast feature map, the recorded runs used the existing optional L1 MEX.

~~~sh
python tools/audit_v11.py
python tools/audit_v11.py --raw rerun/v11
python tools/audit_v11.py --raw results/v11 --verify
~~~

The first command rebuilds eight summary tables in a temporary folder from public fit logs. The second recomputes the tables in the new run directory using the original labels, raw evidence and training logs. With an independent random stream, add `--other-runtime` to skip numerical agreement with archived Octave controls in the joint and synthetic studies. The final command requires the distributed private V11 records. It checks 290 MAT records and the CSV evidence in isolation, including a numerical comparison of all eight summaries. Historical pooled results use published fit-level CSVs. Only code, split indices, metadata and aggregate or fit-level tables are in Git.

## Efficiency

The optional C++ kernels preserve the MATLAB implementation as a fallback. For each validation threshold scale, record the last threshold passed by each score and recover all positive and true-positive counts by suffix sums. Empty predictions use the same highest raw score as the reference. This avoids allocating a prediction cube and preserves ties. [Calibration timings](calibration_speed.csv) include the complete 66-rule search and final metrics. The kernel is automatically selected for at least 4,096 double scores when on the path. The comparisons explicitly enable it even on small inputs.

Sparse cosine search applies the normalized training matrix to one sparse query at a time. Selection retains the first training row on tied scores and clips negative weights after ranking. The similarity scratch for 3,600 training rows drops from up to 512 × 3,600 doubles to 3,600 doubles plus a short list. This bound excludes inputs, outputs and formatting. The same native code can accumulate dense scores from the transposed sparse feature core. The two [inference paths](sparse_speed.csv) use the same packed snapshots and Weber MEX. Both exclude training and one-time compilation.

| Dataset | Calibration | 1 query | 32 queries | Full test set |
|---|---:|---:|---:|---:|
| Birds | 1.55× | — | — | — |
| Emotions | 1.50× | — | — | — |
| Genbase | 1.49× | 1.19× | 1.24× | 1.23× |
| Medical | 2.07× | 0.97× | 1.04× | 1.36× |
| RCV1-s2 | 2.75× | 1.28× | 3.66× | 5.96× |
| Yeast | 2.03× | — | — | — |

These are medians of six alternating-order paired CPU time ratios on split 1, GNU Octave 9.4 with single-thread BLAS. Timings vary under load. Numeric scores, decisions and neighbor IDs match across all 54 measured prediction pairs. Selected rules, utilities and metrics match on all six datasets. On split 1 the portable and native prediction handles also reproduced stored decisions and scores for all six strict and six refit pipelines. The handles use 64 Weber updates where applicable. For exact reproduction of the benchmark's adaptive stopping in other cases, call `predict_v7(p,X)` for extended and refitted models.

## Figure 4 follow-up on complementary local codes

This optional two-stage extension combines the independently fitted V10 projected global classifier with regularized local intercepts. It changes the transfer mechanism and the objective. The original V10 Weber joint, global-only and local-only fits were run on the very same rows, with separate validation calibration for each arm. The V11 local intercepts also have a standalone arm with its own calibration. Scores are compared on the same named splits throughout.

For a binary training row y, minimize 0.5 times squared distance from b to y plus 0.01 times the squared L1 norm of b, with a support cap of floor(s/3). Here s is the larger of 10 and the number of labels plus one. For k retained positives the exact minimizer has value 1/(1+0.02k) on those entries. If the cap binds, ties favor rarer training labels. At prediction the local term L is the softmax average of these codes using cosine similarity times beta. A zero query receives the training mean code. Before V10's common cold-label rule, scores equal (1−gain) G + gain L for global scores G. Only validation chooses decision thresholds from the existing 66 rules. The [packed representation](../../src/mlpc_joint_v11_cores.m) folds G into the first right channel and places local intercepts in bias channels. The identity label core and inactive slots are structural. Their zero counts do not establish an effect of the penalty. Effective query codes may be dense.

The local text map uses V10's training-weighted vocabulary. Dense data use the hyperbolic tangent of training-standardized, clipped inputs. For datasets containing training rows without positives, multiply each transformed column by the square root of its largest absolute cross-product with centered labels scaled by inverse square root of positive count. Normalize all local inputs to unit length. Historical main training and validation guided representation exploration, including raw cosine and alternative supervised weights. The [final pilot](joint_pilot.csv) conditioned on those maps, averaging all five validation metrics equally over five main splits. The final grid crossed gains .15, .35, .55 with beta 6, 12, 24, 48. The frozen (gain, beta) choices were (.15, 48) for Birds, (.55, 12) for Emotions and (.35, 12) for Genbase. Main and evaluation rows can overlap. Both V10 and V11 blocks used the same choices, frozen before scoring this extension.

~~~matlab
setup_mlpc
test_joint_v11
out=fullfile('rerun','v11');
run_joint_v11(out)
pilot_joint_v11(fullfile(out,'joint_pilot.csv')) % optional historical replay
~~~

~~~sh
python tools/audit_joint_v11.py --directory rerun/v11
python tools/audit_joint_v11.py --summary-only
~~~

The raw audit reconstructs the local code table, similarity maps, pooled intervention, validation rules and predictions. It also checks the V10 controls on all overlapping historical splits against the published metrics, including the grouped study. For independent reruns with different linear algebra or RNG, append `--other-runtime` to the raw command to skip archived score equality alone.

| [Ten row-random splits](joint_summary.csv) | ACC | Example AUC | Macro F1 | Micro F1 | Label AUC |
|---|---:|---:|---:|---:|---:|
| Birds | .240543 | .471200 | .478268 | .585843 | .870731 |
| Emotions | .589118 | .859365 | .692008 | .704747 | .859519 |
| Genbase | .985859 | .998703 | .720899 | .985236 | .998364 |

All 12 Table III targets for these datasets were met using either AUC on the V11 block, on V10 and overall. V11 strictly beats both separately fitted V10 global and local controls on 8/12 or 7/12 pooled means with example or label AUC. V10 joint on the same ten splits achieves 8/12 and 8/12. Against the V10 joint directly V11 improves 7/12 or 8/12 means. Against both its own components the V11 mixture leads on 7/12 for either AUC. These comparisons provide mixed evidence for classification superiority.

[Score MSE](joint_fits.csv) improves over the standalone global, anchor-only and pooled predictions on all 30 fits. It also improves over the previous joint on 27/30 fits and over the V10 local fit on 26/30. Replacing transferred codes by their training mean changes binary decisions on every fit. Shuffling the transferred local terms across test queries with the decision rule fixed increases MSE in all 600 comparisons. The 20 shuffles per fit are dependent controls. Median V10 joint / V11 mixture CPU ratios were 1.18 for fitting and 2.82 for prediction across 30 single paired measurements. The algorithms differ and timings depend on load. This ablation does not replace the full six-dataset benchmark.

### Genbase exact-input disjoint check

The five [grouped folds](joint_grouped.csv) use V10's identical deterministic grouping of 662 rows into 206 unique inputs. Each input appears once as test and once as validation across folds. The [out-of-fold metrics](joint_grouped_oof.csv) weight rows for ACC, example AUC and score MSE, and aggregate [per-label counts](joint_grouped_counts.csv) before computing F1. One test fold contains 149 copies of one input and lacks valid label AUC. The final column averages across the four valid folds.

| Model | ACC | Example AUC | Macro F1 | Micro F1 | MSE | Mean valid-fold label AUC |
|---|---:|---:|---:|---:|---:|---:|
| V10 Weber joint | .949198 | .995407 | .674647 | .950413 | .002624 | .992438 |
| V11 mixture | .968630 | .996281 | .676910 | .966132 | .002499 | .993472 |
| Anchor only | .958535 | .997828 | .627559 | .953237 | .002911 | .994323 |

The mixture improves every listed result relative to V10 joint, V10 global and V10 local on identical groups. The standalone local intercepts yield higher AUC. ACC and Micro F1 remain below the paper's row-level targets under this harder evaluation.

## Within-group sparsity from fully dense starts

This separate linear experiment uses the [V10 matched-cost method](../v10/README.md). The three Table IV datasets share a fixed search policy across all five arms. The number of retained groups and the fraction of exact zeros are measured at the end of fitting. Every row of each core must be nonempty and the active-row zero fractions in A, B and C must reach 75%, two thirds and 75% respectively. These project thresholds exclude input columns that are zero throughout training.

V10 exposed an Emotions anchor failure. We froze the V11 multiplier order 1, 1.25, 0.8, 1.125, 8/9, 1.5, 2/3, 2, 0.5 before scoring V11. Each candidate starts from the same dense initialization within an arm. At a given multiplier, all arms share the same starting loss and per-core regularization costs. The first feasible fit wins. If the grid runs out, the method returns the original anchor with `p.feasible=false`. Validation calibrates each fit's thresholds. Only training support determines stopping. There is no hard mask or post-fit zeroing.

| V11, 15 cases per arm | Feasible at 1 | Feasible under policy | Selected fits retaining every row | Total candidate fits |
|---|---:|---:|---:|---:|
| (2,2) | 15 | 15 | 15 | 15 |
| (2,1) | 6 | 10 | 15 | 59 |
| (1,2) | 0 | 0 | 0 | 135 |
| (1,1) | 0 | 0 | 0 | 135 |
| Ridge | 0 | 0 | 15 | 135 |

Both degree-one arms lost all local B rows on every tried multiplier here. These results support a sparsity advantage at the tested cost range. The four ESTF variants meet 48/48 Table IV targets using example AUC and 44/48 using label AUC, with four Genbase label-AUC misses. The (2,2) policy strictly leads the other three on only 2/12 means under either convention. This separate linear study cannot establish uniform predictive superiority.

For (2,2), the 30 historical anchor replays reproduce all 150 archived V10 metric values. Including the 15 new cases, 44/45 anchors pass and all 45 selected fits pass in 46 attempts. The minimum A/B/C zero percentages are 75.00%, 81.28% and 85.30%. Only Emotions V10 split 1 changes. At 1.25 it meets all three targets, but its ACC drops from .539496 to .519188 and Micro F1 from .659529 to .643299. This historical adjustment informed the policy. All V11 (2,2) scores remain identical to their anchors.

A separate [training-only sensitivity study](penalty_stress.csv) varies warm-start seeds 62001–62020 on each V11 Emotions training set. Of 100 starts, 92 pass immediately, one passes at 1.25 and seven at 0.8, for 115 attempts. These are repeated starts on five partitions. There are no validation or test results in this diagnostic.

~~~matlab
setup_mlpc
test_penalty_v11
out=fullfile('rerun','v11');
run_penalty_v11(out)
stress_penalty_v11(out)
~~~

~~~sh
python tools/audit_penalty_v11.py --directory rerun/v11
python tools/audit_penalty_v11.py --summary-only
~~~

The raw audit checks the 510 [candidates](penalty_candidates.csv) and 210 [readouts](penalty_fits.csv), including 66-rule calibration and exact supports. For the 45 selected (2,2) fits it recomputes row counts, training loss, regularized objective, cosines, 64 Weber steps and test scores from the saved cores and neighbor IDs. In Octave 9.4 with one BLAS thread, maximum absolute test-score disagreement with NumPy was below 5e−16. The [public summary](penalty_summary.csv) reports paired mean changes from the anchor in each metric's delta column.

## Figure 3 and recovery limits

[Paired observations](recovery_pairs.csv) · [Summary](recovery_summary.csv)

V11 uses the existing reconstructed designs, one observation per individual. Each V9 fit uses the 50-sweep cap and inferred support. The four stages share the fitted A and support masks. Stage 1 is the V10 deviation-regularized C solve. Stage 2 reweights it once, keeping the V10 ridge coefficient fixed. For each training individual take the norm of the residual from the fitted global row divided by the feature norm. The weight is the median of those ratios divided by that individual's ratio, clipped to [0.2, 5] with machine-epsilon floors. The code adjusts the dual normalization using the trace of the weighted kernel. Only compare weighted_start with weighted_end, which record the restricted objective of this one C update.

Stage 3 scales the local B rows of stage 1 by 0.2. Stage 4 does the same to stage 2. Both keep the actual global row unchanged, retaining every learned support entry. This is a post-fit prediction adjustment. The V10 centered readout (old_readout) can produce dense codes and is a separate comparator. Hyperparameters were selected using synthetic probe errors only on development seeds 60401–60409. No evaluation seeds informed the choices. These are extensions of the reconstructed model.

| Exclusive penalty | V10 raw | Reweight only | Attenuate only | V11 combined | Lower than V10 raw |
|---|---:|---:|---:|---:|---:|
| Figure layout, 62501–62520 | .926025 | .922114 | .914794 | .914080 | 40/40 |
| Nominal layout, 63501–63510 | .902745 | .896370 | .891381 | .888129 | 19/20 |
| Both new blocks | .918265 | .913533 | .906990 | .905430 | 59/60 |
| V10 archive, 56501–56515 | .934225 | .930757 | .924166 | .923102 | 29/30 |

Each seed produces two panels. The summary with panel 0 uses both and reports the standard deviation of seed-averaged paired changes. Probe relative RMSE compares the effective coefficient maps on independent isotropic features for the same individuals. The new combined model beats pooled codes on 56/60 cases (.905430 vs .906607), the permutation reference on 59/60, and the V10 centered readout on 36/60 (.906516). Most improvement over raw V10 comes from attenuation. The extra reweighting helps on 31/60 cases. The matched ridge result of .905437 is nearly identical. Training relative RMSE rises from .328389 to .640471. Column alignment based on endpoint cosine similarities can change after scaling local rows, so aligned C support F1 shifts from .454208 to .452692 despite identical masks before alignment. Independent NumPy contraction of all 720 stored fit records in the experiment agreed with the reported raw, pooled and permutation errors within 2.3e−14.

### How much of the true C could be recovered with perfect side information?

The rank diagnostic runs only after fitting. Even with known A, B and true support, each feature vector yields partial information about C. For an active edge (a,b), form a column of H_i equal to A(:,a) times the sum of local and global B coefficients for b. The sum over individuals of rank(H_i) bounds the number of independent scalar constraints. For the figure layout each active edge has a coefficient on all 40 features, so this bound is attained almost surely. The 39 Gaussian feature rows have full row rank, allowing independent inner products for each edge. For probes spanning the full feature space at every individual, sum the ranks of the vertically stacked H_i restricted to each feature's edges.

| Reconstructed figure | Active C coefficients | Rank from one probe each | Rank with full feature coverage | Single-probe MSE floor |
|---|---:|---:|---:|---:|
| Panel 1 | 1,280 | 307 | 1,280 | 76.02% |
| Panel 2 | 1,280 | 227 | 680 | 82.27% |

The last column is a lower bound on expected squared C estimation error divided by expected squared C norm. Conditional on the true support, A, B and X, the active coefficients are independent standard Gaussians. Each null direction retains unit variance even with noiseless responses. The bound is one minus the rank divided by the active count. With full feature coverage, panel 2 still leaves 600 unknown directions unobservable. For nominal layouts the single-probe rank is an upper bound and the error floor may be conservative. These limits concern recovering the coefficients, a different quantity from predicting label scores or identifying the support.

~~~matlab
setup_mlpc
test_recovery_v11
reproduce_recovery_v11(fullfile('rerun','v11'))
~~~

~~~sh
python tools/audit_recovery_v11.py --directory rerun/v11
python tools/audit_recovery_v11.py --check
~~~

The CSV audit verifies coverage, support fractions, the attenuation and permutation identities, and the V10 archive. For a fresh rerun under a different random stream, pass --other-runtime with --directory rerun/v11 to skip numerical agreement with the archived Octave fits. The public tables contain diagnostics only. Recompute the fitted factors using the MATLAB functions.
