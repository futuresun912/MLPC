# MLPC and MVMLPC

Two MATLAB and GNU Octave implementations of multi-label personalized classification. Both learn a shared classifier and an individual component for each training example. Choose the method by how your features are organized.

| Method | Input | Paper |
| --- | --- | --- |
| [MLPC](MLPC) | One feature matrix | [Lin et al., ICDM 2023](https://doi.org/10.1109/ICDM58522.2023.00049) |
| [MVMLPC](MVMLPC) | Aligned feature matrices, one per view | [Fei et al., KAIS 2025](https://doi.org/10.1007/s10115-025-02449-8) |

## Quick start

Run from the repository root. Both demos generate synthetic data locally and hold out separate validation and test sets. No downloads or compiler are required.

~~~matlab
setup_mlpc
demo_icdm           % Single-view ESTF
demo_kais('TT')     % Multi-view tensor train
~~~

For multi-view learning, choose `'TT'`, `'TR'` or `'CP'`. To try the optional validation-selected transfer model, run `demo_transfer('TR')`.

## Using your data

Each row is one example. Keep the row order aligned across views and use binary label matrices. The guides include training and prediction examples and BibTeX for each paper.

- [MLPC guide](MLPC/README.md) covers the linear pipeline and the four exclusive penalties.
- [MVMLPC guide](MVMLPC/README.md) covers the three tensor formats, code transfer and optional native acceleration.

Run `test_icdm` and `test_kais` after setup to check both implementations. The single-view and shared routines live in [src](src). The KAIS implementation lives in [MVMLPC/src](MVMLPC/src). The older [multiview](multiview) module remains available for earlier benchmarks.

The [MLPC V11 reproduction guide](https://github.com/futuresun912/MLPC/tree/92b642e8df0594c1c4d491d9b6d3877198ea8690) covers the earlier pipelines, data preparation and results. The original `demo_mlpc` and `run_v11` commands remain available.
