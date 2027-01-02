# MLPC

Single-view MATLAB and GNU Octave implementation of [Multi-Label Personalized Classification via Exclusive Sparse Tensor Factorization](https://doi.org/10.1109/ICDM58522.2023.00049), ICDM 2023. The model combines a shared classifier with an individual classifier. New examples receive local coefficients from a cosine-weighted geometric median in coefficient space.

## Quick start

Run from the repository root. The tests and synthetic demo require no downloads, compiler or external toolboxes.

```matlab
setup_mlpc
test_icdm
[pipeline, metrics] = demo_icdm();
```

## Your data

Supply one feature matrix per split with samples in rows and matching columns. Each label matrix contains one binary column per label. Keep the test rows separate until prediction.

```matlab
[p, info] = mlpc_pipeline(Xtrain, Ytrain, Xval, Yval);
[scores, labels, parts] = mlpc_infer(p, Xtest);
metrics = mlpc_metrics(Ytest, scores, labels);
```

The [linear pipeline](../src/mlpc_pipeline.m) selects a joint (2,2) fit using training-factor sparsity and calibrates thresholds on validation rows. For sparse inputs with over 10,000 features, it selects 1,536 training features for the tensor while retaining all features for neighbor search. Use `info.search` to inspect the fitting attempts.

For custom ranks, regularization or ablations, use [mlpc_train](../src/mlpc_train.m) with [mlpc_infer](../src/mlpc_infer.m). For direct access to the cores without preprocessing or threshold calibration, use `mlpc_fit`, `mlpc_predict` and `mlpc_selectors`. The solver supports all four choices of `p,q` in {1,2}, a ridge control, and joint, global or local fitting.

```matlab
opts = struct('r1', min(6, size(Ytrain,2)), 'r2', 8, ...
              'p', 2, 'q', 2, 'mode', 'joint', 'max_iter', 100);
[p, trace] = mlpc_train(Xtrain, Ytrain, Xval, Yval, opts);
[scores, labels] = mlpc_infer(p, Xtest);
```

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

