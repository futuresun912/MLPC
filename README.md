# MLPC · Multi-Label Personalized Classification

An independent MATLAB implementation of Lin et al., [Multi-Label Personalized Classification via Exclusive Sparse Tensor Factorization](https://doi.org/10.1109/ICDM58522.2023.00049), IEEE ICDM 2023, pp. 398–407. Includes the four ESTF penalties, inductive Weber prediction, the multi-view extension and experiments for Tables III–IV and Figures 3–7.

**V11** provides one training interface, a portable prediction path and optional CPU acceleration. The original linear objective, the constrained benchmark and the experimental extensions have separate results.

## Quick start

Run from the project root. The smoke tests use synthetic inputs. The public audit uses only the committed CSVs.

~~~matlab
setup_mlpc
run_v11(fullfile('rerun','v11'),'smoke')
~~~

~~~sh
python -m pip install numpy scipy
python tools/audit_v11.py
~~~

For real data, [prepare the datasets](#reproduction) or use the prepared MAT files. A complete example for the first Medical split follows.

~~~matlab
setup_mlpc
d=load('data/medical.mat','X','Y');
[I,J,T]=v4_split('medical',1,'v11',size(d.X,1));
[p,info]=mlpc_pipeline(d.X(I,:),d.Y(I,:),d.X(J,:),d.Y(J,:),'extended','medical',17);
infer=compile_v11(p);
[S,H]=infer(d.X(T,:));
disp(info.within)
disp(mlpc_metrics(d.Y(T,:),S,H))
~~~

Rows are examples. Use matching feature columns, binary targets and a separate validation set. For your own data start with `p=mlpc_pipeline(X,Y,Q,V)`, where Q and V hold validation features and labels. Save the fitted p and rebuild the inference handle after loading.

| Method | Training and intended use |
|---|---|
| `linear` (default) | Linear ESTF with the (2,2) penalty, a training-only sparsity screen and Weber prediction. Wide text data use a feature shortlist. |
| `exclusive` | Unmasked dense initial cores, matched initial costs and the first regularization level meeting all row and sparsity checks. Inspect `p.feasible`. Tested on the three Table IV datasets. |
| `joint` | Two-stage projected global TT plus local intercepts transferred by cosine softmax. A separate Figure 4 extension evaluated on Birds, Emotions and Genbase. |
| `extended` | Fixed dataset-specific benchmark with explicit core budgets and auxiliary scores. Supply the dataset name in the sixth argument. |
| `refit` | Freeze the extended model's validation choices and train on the combined development set. Supply the same dataset name. |

`info.within` measures exact zeros within active rows of A, B and C. Check `info.allGroups` separately. Structural zeros in the joint model and projected budgets in the extended model need separate interpretation. The [unmasked controls](results/v11/penalty_summary.csv) measure the regularizer from dense starts.

## V11 results

| Comparison | Example AUC | Label AUC |
|---|---:|---:|
| Linear ESTF, five new splits, Table III | 24/24 | 21/24 |
| Extended, five new splits, Table III | 24/24 | 23/24 |
| Extended, 55 splits, Table III | 24/24 | 24/24 |
| Extended, 25 splits, Table IV | 48/48 | 48/48 |
| Development refit, ten splits, Table III | 24/24 | 24/24 |

Counts compare means with published thresholds. Repeated holdouts overlap. The original split indices and AUC convention are unavailable. The two AUC definitions use the same predictions. On the new five splits Medical label AUC is .957595 vs .958 with 60% training and .968658 after the 80% refit.

| 80% refit, ten splits | ACC | Example AUC | Macro F1 | Micro F1 | Label AUC |
|---|---:|---:|---:|---:|---:|
| Birds | 0.226674 | 0.470324 | 0.437983 | 0.564579 | 0.872661 |
| Emotions | 0.608529 | 0.861487 | 0.704107 | 0.716555 | 0.860734 |
| Genbase | 0.987740 | 0.997843 | 0.734205 | 0.987182 | 0.998247 |
| Medical | 0.797696 | 0.984671 | 0.397140 | 0.817554 | 0.964336 |
| RCV1-s2 | 0.458711 | 0.935637 | 0.372302 | 0.525174 | 0.930770 |
| Yeast | 0.600716 | 0.862200 | 0.524667 | 0.713192 | 0.772954 |

In the matched dense-start study, (2,2) keeps every group and meets all three project sparsity targets in 45/45 fits. In the Figure 4 extension, replacing individualized codes with their mean increases score MSE on 30/30 fits. Neither method consistently leads all four classification metrics. In 60 new synthetic cases, raw map relative RMSE improves from .918265 to .905430, while aligned C support F1 slips from .454208 to .452692.

[Full evidence and limitations](results/v11/README.md) · [Table III](results/v11/summary.csv) · [Table IV](results/v11/variants.csv) · [Refits](results/v11/development_summary.csv) · [Personalization](results/v11/joint_summary.csv) · [Synthetic recovery](results/v11/recovery_summary.csv)

## Optional acceleration

With a configured C++ compiler, run `build_native_v11()` after setup, then `infer=compile_v11(p,true)`. The compiled sparse search streams one query at a time. Against the previous packed native predictor, the median CPU speedups for full batches were 1.23× on Genbase, 1.36× on Medical and 5.96× on RCV1-s2. Single-query Medical was slightly slower. Both paths use the same 64-step Weber solver where applicable. See [timing data](results/v11/sparse_speed.csv) and the [multi-view implementation](multiview/README.md).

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

For the full V11 run, choose an unused output directory. Running all stages can take a while, especially the 510 dense-start candidate fits.

~~~matlab
setup_mlpc
run_v11()
~~~

~~~sh
python tools/audit_v11.py --raw rerun/v11
~~~

With the prepared V11 evidence, check `python tools/audit_v11.py --raw results/v11 --verify` directly. Testing used GNU Octave 9.4 with one BLAS thread and static MATLAB R2021a checks. For independent MATLAB runs with different random streams use `--other-runtime` on a fresh output directory. See the [stage guide](results/v11/README.md) for details.

## Earlier implementations

The [V10 study](results/v10/README.md), [V9 study](results/v9/README.md) and [archived V1–V10 instructions](https://github.com/futuresun912/MLPC/blob/8743ea3e537f250a3484feea5b15aafccfcc3857/README.md) remain available. Existing entry points and recorded results are preserved.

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
