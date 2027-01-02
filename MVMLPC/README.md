# MVMLPC

[Fei et al., KAIS 2025](https://doi.org/10.1007/s10115-025-02449-8) combine shared and individual classifiers through multi-view tensor factorization. This implementation supports tensor train (`TT`), tensor ring (`TR`) and canonical polyadic (`CP`) formats.

## Run the examples

Run from the repository root in MATLAB or GNU Octave. Each demo generates two views and five labels with the same fixed 60/20/20 split. The scores illustrate API usage.

```matlab
setup_mlpc
demo_kais('TT')            % Geometric-median transfer
demo_transfer('TR')        % Ridge transfer, no pair correction
demo_transfer('CP',true)   % Ridge transfer with pair correction
test_kais                  % Offline regression tests
```

## Fit and predict

Each split contains a cell vector of numeric feature matrices. Match the row order across views and provide an aligned binary label matrix. Each view can have its own width, which must stay fixed across splits. Use `{X}` for one view.

```matlab
opts = struct('format','TT');
[m, history] = mvmlpc_train(Xtrain, Ytrain, Xval, Yval, opts);
[scores, labels, parts] = mvmlpc_apply(m, Xtest);
metrics = mlpc_metrics(Ytest, scores, labels);
```

The default estimates local coefficients by a weighted geometric median of training neighbors. The diagnostic output `parts` separates global and local scores. For all three formats with these defaults, call [mvmlpc_train_formats](src/mvmlpc_train_formats.m). See [mv_options](src/mv_options.m) for ranks, penalties and feature transforms.

## Optional ridge transfer

The [transfer extension](src/mvmlpc_train_path.m) predicts local coefficients from features. It uses leave-one-out ridge responses during training and selects the transfer strength and decision thresholds on validation rows. No test labels enter this process.

```matlab
opts = struct('format','all');
[p, h] = mvmlpc_train_path(Xtrain, Ytrain, Xval, Yval, opts, false, false);
[scores, labels] = mvmlpc_infer(p.TT, Xtest);
disp(h.TT.selection)
```

- `'all'` shares preprocessing across `p.TT`, `p.TR` and `p.CP`. Each model has its own factors and validation choices. For a single format, pass `'TT'`, `'TR'` or `'CP'` and use `mvmlpc_infer(p, Xtest)`.
- The sixth argument controls refitting on the combined training and validation rows after freezing calibration. It defaults to `false`.
- The seventh argument controls a cross-view pair correction. It defaults to `true` in the training function. The example turns both options off.

The returned predictors are frozen. Use `mvmlpc_infer` for scores and labels. Separate component diagnostics require an uncompiled model.

## Optional acceleration

After `setup_mlpc`, run `build_mvmlpc`, `build_mv_design`, `build_mv_infer`, `build_mv_sweep` and `build_mv_batch` in order with a configured C++ compiler. Rerun `test_kais` to check the native kernels. The default portable code needs no compilation.

## Citation

[Both papers in BibTeX](../CITATIONS.bib)

```bibtex
@article{fei2025mvmlpc,
  author  = {Fei, Luhuan and Lin, Weijia and Wang, Jiankun and Sun, Lu and Kudo, Mineichi and Kimura, Keigo},
  title   = {Multi-view multi-label personalized classification via generalized exclusive sparse tensor factorization},
  journal = {Knowledge and Information Systems},
  volume  = {67},
  number  = {9},
  pages   = {8023--8057},
  year    = {2025},
  doi     = {10.1007/s10115-025-02449-8},
  url     = {https://doi.org/10.1007/s10115-025-02449-8}
}
```
