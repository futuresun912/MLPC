# MLPC · Multi-Label Personalized Classification

An independent MATLAB implementation of Lin et al., [Multi-Label Personalized Classification via Exclusive Sparse Tensor Factorization](https://doi.org/10.1109/ICDM58522.2023.00049), IEEE ICDM 2023, pp. 398–407. Includes the four ESTF penalties, inductive Weber prediction, the multi-view extension and experiments for Tables III–IV and Figures 3–7.

## V10 results

The extended classifiers reach all **24 Table III means on 50 repeated holdouts** and all **48 Table IV means on 20 holdouts** with either AUC convention. On five new splits alone they reach 24/24 with example AUC and 23/24 with label AUC. Medical label AUC is .957331 against .958. The paper's split indices and exact AUC convention are unavailable. These extensions include feature maps, explicit support budgets and auxiliary scores.

A separate **80% refit** freezes the original validation choices, then fits on training plus validation rows. It improves all 30 metric means on the five new splits, counting both AUC conventions. It reaches 24/24 by either convention, with no changes to the test sets. The minimum fractions of exact zeros within active A/B/C rows are 75.00%, 70.00% and 79.997%. These are core measurements only.

| 80% refit, five splits | ACC | Example AUC | Macro F1 | Micro F1 | Label AUC |
|---|---:|---:|---:|---:|---:|
| Birds | 0.225880 | 0.472790 | 0.445701 | 0.568071 | 0.882707 |
| Emotions | 0.627311 | 0.872129 | 0.714189 | 0.725780 | 0.872244 |
| Genbase | 0.988258 | 0.997318 | 0.739614 | 0.989391 | 0.998290 |
| Medical | 0.786888 | 0.981607 | 0.404647 | 0.803508 | 0.960013 |
| RCV1-s2 | 0.452281 | 0.935780 | 0.379360 | 0.520248 | 0.931655 |
| Yeast | 0.599205 | 0.861957 | 0.521963 | 0.712477 | 0.774368 |

The **unmasked linear ESTF** reaches 24/24 or 21/24 on the new splits. A controlled study starting from dense cores retains every group in 30/30 (2,2) fits and meets all three engineering sparsity targets in 29/30 at matched initial cost. Joint predictions improve squared score error against pooled codes on 29/30 matched fits. Consistent predictive dominance and exact latent support recovery remain unestablished.

[Reproduction and evidence](results/v10/README.md) · [Table III](results/v10/summary.csv) · [Table IV](results/v10/variants.csv) · [Linear ESTF](results/v10/linear_summary.csv) · [Refits and multi-view](results/v10/extensions_summary.csv) · [Personalization](results/v10/joint_summary.csv) · [Penalties](results/v10/penalty_summary.csv) · [Recovery](results/v10/recovery_summary.csv)

### Quick start

Run at the repository root. Smoke tests and the public audit require no datasets. For the refit example, follow [data preparation](#reproduction).

~~~matlab
setup_mlpc
run_v10(fullfile('rerun','v10'),'smoke')
d=load('data/medical.mat','X','Y');
[I,J,T]=v4_split('medical',1,'v10',size(d.X,1));
p=fit_v7('medical',1,'v10');
[S,H]=predict_v7(p,d.X(T,:));
q=refit_v10('medical',d.X([I;J],:),d.Y([I;J],:),p,17);
[S80,H80]=predict_v7(q,d.X(T,:));
~~~

~~~sh
python tools/audit_v10.py
~~~

For all stages use `setup_mlpc; run_v10()` and then `python tools/audit_v10.py --raw rerun/v10`. Testing used GNU Octave 9.4 with one BLAS thread and MATLAB R2021a static checks. The [two-view code](multiview/README.md) reduced CPU time on Yeast by median factors of 2.26 for training and 9.70 for prediction in eight paired comparisons.

<details>
<summary>V9 results and usage</summary>

## V9 results

The **unmasked linear ESTF** reaches all **24/24 Table III means** using example AUC in each of two five-split blocks. Label AUC gives **21/24** in both. Genbase, Medical and Yeast remain below their AUC targets. Across 60 fits the minimum within-active-row zero fractions for A, B and C are **78.57%, 72.66% and 83.70%**. These are measurements on fitted cores. RCV1-s2 uses training-only selection of 1,536 features for C.

The **extended V7 pipeline** uses explicit core constraints, dataset-specific representations and additional score terms. It reaches **24/24** Table III means over 45 holdouts and **48/48** Table IV means over 15 holdouts under either AUC definition. The new five alone reach 24/24 or 23/24 on Table III. Yeast label AUC is .75632 against .758. A separate 80% development refit raises it to .76792 on those splits. The paper's original indices and AUC convention remain unknown.

| Extended model, 45 splits | ACC | Example AUC | Macro F1 | Micro F1 | Label AUC |
|---|---:|---:|---:|---:|---:|
| birds | 0.20177 | 0.45124 | 0.40338 | 0.51896 | 0.86073 |
| emotions | 0.59902 | 0.85035 | 0.69399 | 0.70557 | 0.85557 |
| genbase | 0.98937 | 0.99825 | 0.72687 | 0.98984 | 0.99801 |
| medical | 0.78895 | 0.98047 | 0.37835 | 0.80763 | 0.96103 |
| rcv1s2 | 0.44597 | 0.93255 | 0.35131 | 0.51281 | 0.92240 |
| yeast | 0.58224 | 0.85377 | 0.51156 | 0.69803 | 0.75979 |

[Study, commands and limitations](results/v9/README.md) · [Unmasked linear](results/v9/linear_summary.csv) · [Table III](results/v9/summary.csv) · [Table IV](results/v9/variants.csv) · [Yeast refits](results/v9/yeast_summary.csv) · [Personalization](results/v9/personal_summary.csv) · [Recovery](results/v9/recovery_summary.csv)

### Quick start

Run from the repository root. See [data preparation](#reproduction) for the full experiments. The smoke tests use synthetic inputs. The published summaries can be checked with Python, NumPy and SciPy.

~~~matlab
setup_mlpc
run_v9(fullfile('rerun','v9'),'smoke')
d=load('data/medical.mat','X','Y');
[I,J,T]=v4_split('medical',1,'v9',size(d.X,1));
% Unmasked linear (2,2) ESTF
[p,h]=mlpc_linear_v9(d.X(I,:),d.Y(I,:),d.X(J,:),d.Y(J,:),17);
[S,H]=mlpc_infer(p,d.X(T,:));
% Optional projected model with transfer training and validation shrinkage
[q,trace]=mlpc_personal_v9(d.X(I,:),d.Y(I,:),d.X(J,:),d.Y(J,:));
infer=compile_personal_v9(q,false);
[Sc,Hc]=infer(d.X(T,:));
% Extended benchmark
model=fit_v7('medical',1,'v9');
[Sb,Hb]=predict_v7(model,d.X(T,:));
~~~

~~~sh
python tools/audit_v9.py
~~~

For the full run use `setup_mlpc; run_v9()` followed by `python tools/audit_v9.py --raw rerun/v9`. Optional inference acceleration uses `build_weber_v7(); infer=compile_personal_v9(q,true);`. The prepacked RCV1-s2 benchmark improved single-query CPU time by a median factor of 5.23 and full-batch time by 1.40, excluding the one-time packing cost. Timings depend on system load and batch size.

No consistent superiority of the joint estimator or (2,2) penalty was found. Exact latent support recovery remains unresolved. Validation used GNU Octave 9.4. MATLAB compatibility was checked statically.

</details>

<details>
<summary>V8 results and usage</summary>

## V8 results

On six datasets the **frozen V7 benchmark models** reach **24/24** Table III MLPC means across 40 repeated holdouts. Table IV reaches **48/48** of its own means on ten holdouts. Both counts hold for either AUC definition. On the latest five splits alone, Yeast label AUC falls short (.75612 vs .758). The paper's exact indices and AUC convention are unknown.

| 40 repeated 60/20/20 splits | ACC | Example AUC | Macro F1 | Micro F1 | Label AUC |
|---|---:|---:|---:|---:|---:|
| Birds | 0.20038 | 0.45142 | 0.39911 | 0.51788 | 0.85856 |
| Emotions | 0.59577 | 0.84877 | 0.69128 | 0.70292 | 0.85412 |
| Genbase | 0.98963 | 0.99821 | 0.73080 | 0.99005 | 0.99798 |
| Medical | 0.78786 | 0.98082 | 0.37825 | 0.80690 | 0.96128 |
| Rcv1s2 | 0.44542 | 0.93211 | 0.35136 | 0.51237 | 0.92215 |
| Yeast | 0.58135 | 0.85345 | 0.51147 | 0.69729 | 0.76023 |

V8 adds separate tests of the method. The linear joint model with neighbor transfer improves over its previous version on 16 of 24 with example AUC and 16 of 24 with label AUC. It beats both separately fitted components on 9 of 24 with example AUC and 13 of 24 with label AUC. C support F1 on 120 paired synthetic cases rises from .45464 to .47182. The unmasked (2,2) penalty induces exact zeros but has no consistent predictive advantage. The [full study](results/v8/README.md) includes limitations and per-split evidence. These diagnostics are excluded from the benchmark scores above.

### Quick start

Run `setup_mlpc` at the repository root. [Prepare the data](#reproduction) to use the benchmark example.

~~~matlab
setup_mlpc
test_personal_v8
test_penalty_v8
test_recovery_v8
test_prox_v8
[p,h] = fit_v7('medical',1,'v8');
d = load('data/medical.mat','X','Y');
[I,J,T] = v4_split('medical',1,'v8',size(d.X,1));
[S,H] = predict_v7(p,d.X(T,:));
% Separate linear estimator with transfer-aware training
opt = struct('transfer',.35,'mode','joint','seed',17);
[q,trace] = mlpc_personal_v8(d.X(I,:),d.Y(I,:),d.X(J,:),d.Y(J,:),opt);
[Slinear,Hlinear] = mlpc_infer(q,d.X(T,:));
~~~

The default path needs no compiler. For optional CPU training acceleration run `build_prox_v8()` and set `opt.fastProx=true` before fitting. For cached V7 inference see [the V7 instructions](results/v7/README.md). Numerical checks use Octave 9.4. MATLAB syntax was checked statically.

[Table III](results/v8/summary.csv) · [Table IV](results/v8/variants.csv) · [Personalization](results/v8/personal_summary.csv) · [Penalties](results/v8/penalty_summary.csv) · [Recovery](results/v8/recovery_summary.csv) · [Training time](results/v8/train_speed.csv)

</details>

<details>
<summary>V7 benchmark and usage</summary>

## V7 results

With the extended sparse estimators, **all 24 Table III MLPC means** clear the published targets on six datasets. Both example-wise and label-wise AUC give this result on the 35-split average, on the previous 30 splits, and on five new splits. **All 48 Table IV means** also clear their targets on the new splits under either convention. Twelve entries overlap Table III. Exact paper indices and the authors' AUC convention are unavailable.

| 35 repeated 60/20/20 splits | ACC | Example AUC | Macro F1 | Micro F1 | Label AUC |
|---|---:|---:|---:|---:|---:|
| Birds | .20152 | .45313 | .40036 | .51880 | .85934 |
| Emotions | .59746 | .84990 | .69205 | .70460 | .85483 |
| Genbase | .98996 | .99828 | .72766 | .99042 | .99778 |
| Medical | .78936 | .98055 | .37610 | .80832 | .95946 |
| Rcv1s2 | .44591 | .93235 | .35106 | .51256 | .92258 |
| Yeast | .58208 | .85372 | .51219 | .69782 | .76081 |

Medical label AUC rises from .95489 to .95946 on identical splits, above .958. Example AUC decreases by .00105. All 210 main fits satisfy the explicit core sparsity budgets. The optional CPU MEX gives a median 1.83× inference speedup across 48 comparisons with the same cached models in Octave.

The [original ESTF solver](src/mlpc_fit.m) remains available. V7 adds dataset-specific mapping, support constraints and calibrated scoring. In a separate linear ablation, matching local coefficients to the correct queries improves 18 of 24 means over random assignments. The joint fit beats both independently trained alternatives on 7 of 24. Exact C recovery and uniform superiority of personalization or a particular penalty remain unconfirmed.

[Study and reproduction](results/v7/README.md) · [Table III](results/v7/summary.csv) · [Table IV](results/v7/variants.csv) · [Per-split runs](results/v7/fits.csv) · [Personalization](results/v7/personal_summary.csv) · [Recovery](results/v7/recovery_summary.csv) · [Timings](results/v7/speed.csv)

### Quick start

Run from the repository root after [preparing the data](#reproduction).

~~~matlab
setup_mlpc
test_v7
test_personal_v7
test_recovery_v7
[p,h] = fit_v7('medical',1,'v7');
d = load('data/medical.mat','X');
[~,~,T] = v4_split('medical',1,'v7',size(d.X,1));
infer = compile_v7(p);
[S,H,parts] = infer(d.X(T,:));
~~~

For another split of a supported dataset use `mlpc_train_v7(name,Xtrain,Ytrain,Xval,Yval,seed)` and `predict_v7(p,Xnew)`. The default path needs no compiler. For the optional small-batch path, run `build_weber_v7()` then `infer = compile_v7(p,false,true)`. Numerical tests used GNU Octave 9.4 with single-threaded OpenBLAS. MATLAB R2021a syntax was checked statically.

</details>

<details>
<summary>V6 benchmark and usage</summary>

## V6 benchmark

Across **30 repeated 60/20/20 splits per dataset**, the extended sparse estimators meet **24/24** published Table III MLPC means using example AUC and **23/24** using label AUC. The remaining gap is Medical label AUC, .95500 against .958. The five new splits meet 24/24 means under both definitions. The paper's exact splits and AUC aggregation are unknown. These comparisons use the same scores and decisions for every metric in a fit.

| Dataset | ACC | Example AUC | Macro F1 | Micro F1 | Label AUC |
|---|---:|---:|---:|---:|---:|
| Birds | .20338 | .45024 | .40305 | .52270 | .85829 |
| Emotions | .59871 | .85064 | .69335 | .70589 | .85561 |
| Genbase | .98963 | .99829 | .72414 | .99017 | .99770 |
| Medical | .78650 | .98249 | .37887 | .80612 | .95500 |
| Rcv1s2 | .44678 | .93290 | .35009 | .51325 | .92302 |
| Yeast | .58231 | .85404 | .51354 | .69808 | .76029 |

V6 improves Medical and Yeast label AUC by .00532 and .00576 versus V5 on identical splits. The [original ESTF solver](src/mlpc_fit.m) remains available. V6 uses additional support constraints, dataset-specific feature maps, score corrections and validation calibration. All 180 fitted cores satisfy the budgets. On reconstructed synthetic data, C support F1 rises from .42632 to .45505 in 70 paired comparisons. Exact recovery and consistent benefits from personalization or exclusive regularization remain open.

[Study and reproduction](results/v6/README.md) · [Means and SDs](results/v6/summary.csv) · [Individual runs](results/v6/fits.csv) · [Controls](results/v6/comparisons.csv) · [Synthetic recovery](results/v6/recovery_summary.csv) · [Fixed-support refit](results/v6/projection_summary.csv) · [Timings](results/v6/cache_speed.csv)

### Quick start

After [data preparation](#reproduction), run from the repository root.

~~~matlab
setup_mlpc
test_v6
test_recovery_v6
test_projection_v6
[p,h] = fit_v6('medical',1,'v6');
d = load('data/medical.mat','X');
[~,~,T] = v4_split('medical',1,'v6',size(d.X,1));
infer = compile_v6(p);
[S,H,parts] = infer(d.X(T,:));
~~~

For a new split of a supported dataset use `mlpc_train_v6(name,Xtrain,Ytrain,Xval,Yval,seed)` and `predict_v6(p,Xnew)`. Use the same feature order and representation. The default requires no compiler. Numerical checks used GNU Octave 9.4 with single-threaded OpenBLAS. MATLAB R2021a syntax was checked statically.

</details>

<details>
<summary>V5 benchmark and usage</summary>

## V5 results

The six Table III datasets each have 25 repeated 60/20/20 splits. V5 exceeds all 24 published MLPC means with example-wise AUC. With label-wise AUC it reaches 22 of 24. The two remaining gaps are Medical (.94811 vs .958) and Yeast (.75456 vs .758). The paper's AUC convention and exact splits are unavailable. V5 extends the [original ESTF implementation](src/mlpc_fit.m) with constrained supports, supervised feature maps and calibrated decisions.

| Dataset | ACC | Example AUC | Macro F1 | Micro F1 | Label AUC |
|---|---:|---:|---:|---:|---:|
| Birds | .20233 | .45187 | .40109 | .52096 | .85812 |
| Emotions | .59618 | .84897 | .69347 | .70441 | .85550 |
| Genbase | .99111 | .99853 | .72498 | .99172 | .99815 |
| Medical | .78757 | .98148 | .38111 | .80719 | .94811 |
| Rcv1s2 | .44753 | .93309 | .35136 | .51449 | .92390 |
| Yeast | .57947 | .85275 | .50968 | .69563 | .75456 |

The same splits and V4 controls give label AUC gains of .00141 for Medical and .00751 for Yeast. Six of the 24 example-AUC comparisons improve over V4 and 18 are unchanged. All 150 fits satisfy the explicit core sparsity budgets. Exact support recovery and a uniform gain from personalization remain open. [Full study and reproduction](results/v5/README.md) · [Per-split results](results/v5/fits.csv) · [Means and SDs](results/v5/summary.csv) · [Ablations](results/v5/comparisons.csv) · [Identifiability](results/v5/identifiability.csv)

### Quick start

After [data preparation](#reproduction), run from the repository root.

~~~matlab
setup_mlpc
test_v5
test_yeast_v5
[p,h] = fit_v5('medical',1,'v5');
d = load('data/medical.mat','X');
[~,~,T] = v4_split('medical',1,'v5',size(d.X,1));
infer = compile_v5(p);
[S,H,parts] = infer(d.X(T,:));
~~~

For new data with the same representation use `mlpc_train_v5(name,Xtrain,Ytrain,Xval,Yval,seed)` and `predict_v5(p,Xnew)`. Optional acceleration includes packed sparse prediction on Rcv1s2 and a local MEX build for Yeast. The default requires no compiler. Measurements use GNU Octave 9.4 with single-threaded OpenBLAS. MATLAB R2021a syntax was checked statically.

</details>

## Earlier versions

[Version 6](results/v6/README.md) · [Version 5](results/v5/README.md) · [Version 4](results/v4/README.md) · [Version 3](results/v3/README.md) · [Version 2](results/v2/README.md)

<details>
<summary>V4 benchmark and usage</summary>

## V4 benchmark

The extended MATLAB models exceed all 24 published Table III MLPC means under example-wise AUC in each of four blocks of five holdouts. Under label-wise AUC, the 20-run averages exceed 22 of 24 targets. Medical reaches .94627 against .958 and Yeast reaches .74947 against .758. The original split indices and AUC convention are unknown. The [original ESTF solver](src/mlpc_fit.m) remains available.

| Dataset | ACC | Example AUC | Macro F1 | Micro F1 | Label AUC |
|---|---:|---:|---:|---:|---:|
| Birds | 0.20349 | 0.45497 | 0.40562 | 0.52240 | 0.86346 |
| Emotions | 0.59650 | 0.84511 | 0.69304 | 0.70387 | 0.85247 |
| Genbase | 0.99249 | 0.99868 | 0.73662 | 0.99296 | 0.99798 |
| Medical | 0.78767 | 0.97977 | 0.37888 | 0.80672 | 0.94627 |
| Rcv1s2 | 0.44600 | 0.93271 | 0.35205 | 0.51282 | 0.92458 |
| Yeast | 0.57830 | 0.85019 | 0.50397 | 0.69529 | 0.74947 |

Every row averages 20 repeated 60/20/20 train/validation/test splits. Each split uses a single predictor for every metric. Compared with V3 on those same splits, 16 of the 24 means improve and 8 are unchanged. Test rows can recur across splits. Genbase has many identical input rows across partitions. The [full study](results/v4/README.md) includes the [new block](protocol/v4), [means and SDs](results/v4/summary.csv), [individual runs](results/v4/fits.csv), [personalization](results/v4/comparisons.csv), [synthetic recovery](results/v4/recovery_summary.csv) and [timings](results/v4/cache_speed.csv).

### V4 quick start

After [data preparation](#reproduction) run these commands from the project root.

~~~matlab
setup_mlpc
test_v4
test_local_v4
test_yeast_v4
test_recovery_v4
[p,h] = fit_v4('emotions',1,'v4');
infer = compile_v4(p);  % Optional snapshot for repeated queries
d = load('data/emotions.mat','X');
[~,~,T] = v4_split('emotions',1,'v4',size(d.X,1));
[S,H,parts] = infer(d.X(T,:));
~~~

For your own data with a matching representation, call `mlpc_train_v4(name,Xtrain,Ytrain,Xval,Yval,seed)` and `predict_v4(p,Xnew)`. [The recipe guide](results/v4/README.md#estimators) explains the constraints and how to rerun the experiments. The source tree has been statically checked for MATLAB R2021a. Runtime measurements use GNU Octave 9.4 and single-threaded OpenBLAS.

</details>

<details>
<summary>V3 benchmark</summary>

## V3 overview

**V3 results.** On six datasets, all 24 published MLPC means in Table III are exceeded using example-wise AUC in each of three sets of five holdouts. With label-wise AUC the counts are 21, 22 and 22 out of 24. The paper does not specify its AUC aggregation or release the original split indices. Treat the comparisons as descriptive. Full sparse support recovery and universal gains from personalization remain unconfirmed.

[Methods and limitations](results/v3/README.md) · [Per-split results](results/v3/summary.csv) · [Ablations](results/v3/comparisons.csv) · [Synthetic recovery](results/v3/recovery_summary.csv) · [Timing](results/v3/speed.csv)

## V3 benchmark

Averages across the 15 repeated splits. The datasets overlap across splits. Each reported row uses one fixed recipe and all metrics on a split come from the same predictor. The primary results exclude the auxiliary Medical dictionary and the separate 80% refits.

| Dataset | ACC | Example AUC | Macro F1 | Micro F1 | Label AUC |
|---|---:|---:|---:|---:|---:|
| Birds | 0.20156 | 0.45321 | 0.40577 | 0.51197 | 0.86187 |
| Emotions | 0.56348 | 0.83798 | 0.67318 | 0.68050 | 0.83886 |
| Genbase | 0.99108 | 0.99844 | 0.73562 | 0.99184 | 0.99732 |
| Medical | 0.78707 | 0.97495 | 0.38313 | 0.80658 | 0.92843 |
| Rcv1s2 | 0.44470 | 0.93185 | 0.35366 | 0.51023 | 0.92466 |
| Yeast | 0.57153 | 0.84791 | 0.49900 | 0.68935 | 0.74360 |

V3 uses a validation-controlled local correction on Birds and Emotions, ranking features for Genbase, Medical and Yeast, and the V2 sparse recipe on Rcv1s2. It preserves explicit zero budgets in the TT cores. [V2 protocol](results/v2/README.md) and [V1 experiments](#v1-linear-benchmark) remain available.

</details>

## Start here

Run from the repository root. The demo and tests need no dataset downloads, Python or additional MATLAB toolboxes. Tested with GNU Octave 9.4.0 and OpenBLAS on CPU. MATLAB R2021a syntax was checked statically. No native MATLAB execution was available.

```matlab
setup_mlpc
test_mlpc
test_sparse
test_residual
test_rank_v3
test_speed
[pipeline, metrics] = demo_mlpc();
```

For your own matrices, each row represents one sample. X is real-valued and Y is a binary matrix with one column per label. Use a separate validation set for calibration.

```matlab
setup_mlpc
% V2 requires at least four labels. Keep sparse text matrices sparse.
opt = struct('r2',10,'lambda1',.01,'lambda2',.1,'max_iter',30);
[pipeline,history,validation] = mlpc_sparse_train(Xtrain,Ytrain,Xval,Yval,opt);
[scores,decisions,parts] = mlpc_sparse_infer(pipeline,Xtest);
metrics = mlpc_metrics(Ytest,scores,decisions);
```

For the original unconstrained ESTF solver and its selector decomposition, use

```matlab
options = struct('r1',size(Ytrain,2),'r2',10,'lambda1',.01,'lambda2',.1);
[pipeline, history, validation] = mlpc_train(Xtrain,Ytrain,Xval,Yval,options);
[scores, decisions, parts] = mlpc_infer(pipeline,Xtest);
metrics = mlpc_metrics(Ytest,scores,decisions);
[selectors, raw, penalties] = mlpc_selectors(pipeline.model);
```

Use `parts.globalScores` and `parts.local` for the shared and personalized predictions. The low-level `mlpc_fit` and `mlpc_predict` take already prepared matrices. For MLC-toolbox data arranged as labels by samples, transpose the label matrix once and convert ±1 targets to 0/1. The scores are regression outputs, not calibrated probabilities.

## Reproduction

1. Prepare the [MULAN datasets](https://mulan.sourceforge.net/datasets-mlc.html). Raw data and per-example predictions stay out of Git. A private distribution containing the MAT files can skip download and use the verification command only. Data remain subject to the source terms.
2. Run `setup_mlpc` and select an experiment below. The saved split permutations in `protocol/` provide a common row order in MATLAB and Octave.
3. Recompute aggregate metrics and verify held-out predictions. The independent audit reads the original labels, model decisions, unthresholded scores, rule, objective sequence and validation logs.

```bash
python -m pip install numpy scipy libarchive-c
python tools/prepare_data.py
python tools/prepare_data.py --verify-only
```

RAR extraction requires a system libarchive with RAR support. Use `--archive-dir PATH` for local RARs or `--arff-dir PATH` for a directory of original ARFF files. See [data manifest](tools/data_manifest.json) for archive and matrix SHA-256 values and the exact union order for Birds.

### V5 training and verification

See the [V5 reproduction guide](results/v5/README.md#reproduction) for the full training run, 80% refits, randomization controls, optional acceleration and independent audit.

### V3 training and verification

~~~matlab
setup_mlpc
[p,h] = fit_v3('emotions',1,'main');
% For new feature rows with the same column order
% [scores,labels,parts] = predict_v3(p,Xnew);
% Reproduce all V3 blocks and diagnostics in a separate directory
reproduce_v3('rerun/v3')
~~~

~~~bash
python tools/summarize_v3.py rerun/v3
python tools/audit_joint.py --directory rerun/v3
python tools/audit_rank.py --directory rerun/v3
python tools/audit_terms_v3.py --directory rerun/v3
~~~

For the saved public CSVs, use `python tools/summarize_v3.py` without arguments. See the [V3 guide](results/v3/README.md) for the 60/20/20 protocol, independent controls and checks for previous releases.

### V2 constrained training

```matlab
setup_mlpc
% Refit a selected configuration, without using saved predictions.
[p,h] = refit_sparse('emotions',1);
% Repeat a search on one dataset, or reproduce the full experiment.
run_sparse_benchmark('birds',1:5,'scratch_run/v2')
reproduce_sparse('rerun/v2')
```

```bash
python tools/summarize_sparse.py rerun/v2
python tools/audit_sparse.py --directory rerun/v2
python tools/audit_sparse.py --directory rerun/v2/extra --protocol protocol/extra
```

To rebuild the public tables without any data download, run `python tools/summarize_sparse.py`. The audits need saved predictions from a full rerun or the private distribution.

### V2 results

Means on the first five splits, using one selected configuration per split for every metric. Thresholds are calibrated on validation data. See [split values, SDs, targets and deltas](results/v2/summary.csv).

| Dataset | ACC | Example AUC | Macro F1 | Micro F1 | Label AUC |
|---|---:|---:|---:|---:|---:|
| Birds | 0.19330 | 0.44579 | 0.41893 | 0.50871 | 0.85281 |
| Emotions | 0.54457 | 0.82054 | 0.65718 | 0.66220 | 0.82216 |
| Genbase | 0.99217 | 0.99742 | 0.71543 | 0.99290 | 0.98901 |
| Medical | 0.79175 | 0.97755 | 0.36989 | 0.80974 | 0.92617 |
| Rcv1s2 | 0.44449 | 0.93279 | 0.36550 | 0.50782 | 0.92572 |
| Yeast | 0.56587 | 0.84723 | 0.48828 | 0.68565 | 0.73193 |

- **Predictions.** The linear-only track also passes 24/24 comparisons on the first set and 23/24 on the second. The broader search includes optional kernel maps and a novelty fallback. It excludes external term associations. With label AUC, the shortfalls are Genbase, Medical and Yeast. The four penalty variants clear all 48 published Table IV means using example AUC, including 12 entries shared with Table III.
- **Sparsity.** Across 60 selected fits, the minimum fractions of exact zeros among active rows were 75.00% in A, 70.00% in B and 79.93% in C. These are aggregate budgets adapted from Fig. 3. For kernel features the C groups belong to the transformed space. On simulated data, even after aligning the latent components, many feature positions remain misidentified.
- **Interpretation.** Independent retuning on Birds, Emotions and Genbase yields 9/12 wins against local-only, 4/12 against global-only and 5/12 against matched ridge. These are descriptive counts. V2 adds constraints to the paper's objective. Keep the original solver below for experiments on the penalty alone.

### Original V1 reproduction

```matlab
setup_mlpc
% Refit just one previously selected linear model and return a reusable pipeline.
[pipeline,h,metrics] = refit_split('emotions',1,'linear');
% Repeat the whole candidate search on one dataset, writing separate files.
run_experiments('birds','scratch_run/main',1:5)
% Or run all six benchmarks, controls, convergence and synthetic diagnostics.
reproduce('rerun')
```

```bash
python tools/summarize.py rerun
python tools/audit_predictions.py --directory rerun/main
```

To inspect shipped aggregate results use `python tools/summarize.py`. In a distribution with saved predictions run `python tools/audit_predictions.py` and optionally `test_refit` in the same numerical environment. The latter retrains split 1 on all six datasets. Floating-point differences in SVD bases, BLAS and random initialization can change a nonconvex fit across platforms.

## V1 linear benchmark

Means and sample standard deviations over five tests. V1 clears 24/24 targets by example AUC and 20/24 by label AUC. One model and one threshold rule per split cover all four metrics. The alternative label-wise AUC is shown separately.

| Dataset | ACC | Example AUC | Macro F1 | Micro F1 | Label AUC |
|---|---:|---:|---:|---:|---:|
| Birds | .1818 ± .0299 | .4418 ± .0255 | .3815 ± .0366 | .4754 ± .0498 | .8292 |
| Emotions | .5461 ± .0225 | .8243 ± .0213 | .6514 ± .0256 | .6580 ± .0230 | .8265 |
| Genbase | .9934 ± .0049 | .9970 ± .0021 | .7158 ± .0428 | .9940 ± .0048 | .9807 |
| Medical | .7895 ± .0216 | .9731 ± .0082 | .3874 ± .0132 | .8088 ± .0175 | .8996 |
| Rcv1s2 | .4424 ± .0113 | .9159 ± .0033 | .3098 ± .0104 | .4958 ± .0084 | .8713 |
| Yeast | .5318 ± .0197 | .8060 ± .0080 | .4678 ± .0222 | .6494 ± .0183 | .6827 |

[All split results](results/all_splits.csv) · [Means, paper values and deltas](results/metrics.csv) · [Experimental protocol](protocol/README.md) · [Multi-view code](multiview/README.md)

Each split uses 60% train / 20% validation / 20% test. Model initialization and preprocessing use the training rows. Validation selects parameters and decision rules without refitting. Results use five fixed permutations, a short candidate list, ridge warm starts and explicit iteration budgets. Every linear winner reached its iteration cap. Table III used a grid and a cap of 1000. The original baseline methods were not rerun. The smallest gain is Genbase AUC at about +.0020. No statistical superiority is inferred from differences in rounded published means.

## V1 method and efficiency

The effective label, sample and feature factors are `A` (L × r1), `B` ((N+1) × r2) and `C` (D × r1r2). The last sample row holds the global vector. Reshaping the i-th row of XC in column-major order gives the r1 × r2 matrix Mᵢ. The predicted training column is A Mᵢ (Bᵢ + Bₙ₊₁)ᵀ. Computing XC together and contracting the sample coefficients avoids an L × D × (N+1) tensor and all Kronecker design matrices. A sparse multiply costs O(nnz(X) r1 r2). The remaining forward work costs O(N r1 r2 + N L r1).

The solver minimizes Eq. 14 after eliminating the auxiliary selectors analytically. Each group pays ‖z‖ₛᵖ with s = pq/(p+q). Groups are label rows, sample rows including the global row, and feature slices. The weights are λ₂, λ₂ and λ₁, respectively. When p=q=2 the algorithm uses the exact row-wise proximal operator of squared ℓ₁. The other three cases use fixed-selector majorization. Their zero coordinates can stay locked. Backtracking accepts nonincreasing block objectives. A product-preserving rescaling balances homogeneous penalties. The optimizer is nonconvex and can converge to different solutions from different starts.

For a new sample, five neighbors are ranked by cosine similarity. Negative weights are clipped and no positive mass gives the global prediction. The modified Weiszfeld solver uses the Gram matrix induced by the full coefficient matrices, preserving their Frobenius geometry in r2 dimensions. The implementation retains training features for neighbor search. Core parameter ratios exclude these features and working memory.

## V1 evidence and limitations

- **Integration.** [Matched controls](results/ablations.csv) retrain global-only, local-only, joint, squared Frobenius and three alternative p,q variants on Birds, Emotions and Genbase. Joint beats global in 12/12 and local in 9/12 mean comparisons. The exceptions are Birds AUC and Micro F1, and Genbase AUC. At p=q=2 the method is strictly best in five and tied best in three of the 12 variant comparisons.
- **Personalization.** [Long-run diagnostics](results/diagnostics.csv) permute only the training-local coefficients 20 times per split. The original pairing improves mean example AUC against the shuffled version on Birds and Emotions. The effect is negligible on Genbase. Removing the local term after fitting sometimes improves AUC. This intervention differs from retraining a global-only model.
- **Sparsity.** [Emotions sweep](results/sparsity.csv) fixes r1=4 and r2=30 and varies both penalties from 1e−4 to 1e4. Exact zeros in A reach 75% for the exclusive penalty versus 0% for the squared Frobenius control. Exclusive ACC wins at two strengths, ties at two and loses at five. Sparsity does not guarantee better accuracy. At r1=L the identity warm start already contains zeros.
- **Synthetic recovery.** [Fig. 3 reconstruction](results/synthetic.csv) gives very small training error but fails to recover all three supports. A [separate continuation experiment](results/continuation.csv) improves some label-side rankings. Feature and sample support remain weak. With 39 observations and 40 features, X has a nullspace. Offsetting local and global sample vectors in opposite directions also preserves fitted values. Exact latent recovery is underdetermined. The unspecified feature slices repeat the illustrated support.
- **Convergence and cost.** All 15 separate diagnostics with a cap of 1000 met the relative tolerance of 1e−4 in 191–541 iterations. In 15 matched forward evaluations the median per-fit speed ratio was 22.1× against explicitly materializing W and evaluating Eq. 8 in a loop. Maximum relative error was below 6e−16. This microbenchmark does not measure end-to-end acceleration over the authors’ implementation or MTPL.
- **Sensitivity.** The [171-point Birds sweep](results/sensitivity.csv) uses a single validation split and 30 iterations per point. Its best points differ from Fig. 6. It does not select parameters for the main table.
- **Multi-view extension.** The tests verify gradients, tensor contractions and Weber distances on small cases. No multi-view real-data performance claim is made.

## Citation

```bibtex
@inproceedings{lin2023mlpc,
  author    = {Weijia Lin and Jiankun Wang and Lu Sun and Mineichi Kudo and Keigo Kimura},
  title     = {Multi-Label Personalized Classification via Exclusive Sparse Tensor Factorization},
  booktitle = {2023 IEEE International Conference on Data Mining (ICDM)},
  year      = {2023},
  pages     = {398--407},
  doi       = {10.1109/ICDM58522.2023.00049}
}
```
