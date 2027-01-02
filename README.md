# MLPC and MVMLPC

MATLAB and GNU Octave implementations of two methods for multi-label personalized classification. Each combines a shared predictor with an individual correction. Choose MLPC for one feature matrix or MVMLPC for several views of the same examples.

| | [MLPC · ICDM 2023](MLPC/) | [MVMLPC · KAIS 2025](MVMLPC/) |
|---|---|---|
| Input | One matrix `X` | Aligned views `{X1, X2, ...}` |
| Model | Exclusive sparse tensor factorization | Tensor train (TT), tensor ring (TR) or CP |
| Fit | [mlpc_pipeline](src/mlpc_pipeline.m) | [mvmlpc_train](MVMLPC/src/mvmlpc_train.m) |
| Predict | [mlpc_infer](src/mlpc_infer.m) | [mvmlpc_apply](MVMLPC/src/mvmlpc_apply.m) |
| Demo | [demo_icdm](MLPC/demo_icdm.m) | [demo_kais](MVMLPC/demo_kais.m) |

## Quick start

Run from the repository root. The demos create synthetic data locally with separate training, validation and test rows. No downloads, toolboxes or compiler are required.

```matlab
setup_mlpc
demo_icdm
demo_kais('TT')     % Also accepts 'TR' and 'CP'
run_tests           % Both methods, tested with GNU Octave 9.4
```

## Your data

Use one row per example. Keep row order aligned across views and supply binary labels with one column per class. Fit on training and validation rows only.

```matlab
% Xtrain, Xval and Xtest are cell arrays for MVMLPC.
model = mvmlpc_train(Xtrain, Ytrain, Xval, Yval, struct('format','TT'));
[scores, labels] = mvmlpc_apply(model, Xtest);
metrics = mlpc_metrics(Ytest, scores, labels);
```

See the [MLPC guide](MLPC/README.md) for custom ranks and penalties. The [MVMLPC guide](MVMLPC/README.md) covers geometric-median prediction, optional ridge transfer and fitting all three tensor formats together. Run `demo_transfer('TR')` to try the ridge extension.

## Citation

Please cite the paper for the method you use. [Download both BibTeX entries](CITATIONS.bib).

- **MLPC** · Lin et al. [Multi-Label Personalized Classification via Exclusive Sparse Tensor Factorization](https://doi.org/10.1109/ICDM58522.2023.00049). ICDM 2023, 398–407.
- **MVMLPC** · Fei et al. [Multi-view multi-label personalized classification via generalized exclusive sparse tensor factorization](https://doi.org/10.1007/s10115-025-02449-8). Knowledge and Information Systems 67, 8023–8057 (2025).

<details>
<summary>Copy BibTeX</summary>

```bibtex
@inproceedings{lin2023mlpc,
  author    = {Lin, Weijia and Wang, Jiankun and Sun, Lu and Kudo, Mineichi and Kimura, Keigo},
  title     = {Multi-Label Personalized Classification via Exclusive Sparse Tensor Factorization},
  booktitle = {2023 IEEE International Conference on Data Mining (ICDM)},
  pages     = {398--407},
  year      = {2023},
  doi       = {10.1109/ICDM58522.2023.00049},
  url       = {https://doi.org/10.1109/ICDM58522.2023.00049}
}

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

</details>

The [earlier research snapshot](https://github.com/futuresun912/MLPC/tree/fd1a744973987f4609c5eff716d3cdbd2d6edda2) includes the V11 benchmark instructions and results.
