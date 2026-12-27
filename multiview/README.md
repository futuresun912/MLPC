# Multi-view MLPC

This independent implementation covers Section VII, equations (25)–(26), for
`p = q = 2`. It uses MATLAB or GNU Octave with no extra toolboxes.

From the project root, run the checks and a small example.

```matlab
addpath('multiview')
test_mvmlpc
rng(7)
X = {randn(50,8), randn(50,4)};
Y = double(rand(50,3) > .5);
opts = struct('rank',[3 4 4], 'lambda1',1e-3, 'lambda2',1e-3, ...
              'k',5, 'maxIter',100, 'tol',1e-4, 'seed',1);
[model, history] = mvmlpc_fit(X,Y,opts);
[scores, parts] = mvmlpc_predict(model,{randn(8,8),randn(8,4)});
```

Each cell is an aligned sample-by-feature matrix. Input views may be sparse.
Supply one rank per link in the tensor train, so V views require V+1 ranks.
Scores have one row per query and one column per label. Apply preprocessing
learned on training data only and choose classification thresholds on validation
data. Neither fitting nor prediction needs test labels.

## Method

For a row of view v, reshape its product with effective core v to an
`r(v) × r(v+1)` matrix. Multiply these matrices in view order between the
label core and the sum of local and global coefficients. This computes the
outer-product prediction without allocating the full coefficient tensor.
`model.cores` stores the label matrix, one flattened core per view, and the
transposed sample matrix with the global coefficient in the last row.

The solver uses the equivalent penalty from Theorem 1. Each feature slice
contributes `lambda1 * norm(slice(:),1)^2`. Each label and sample row,
including the global row, contributes `lambda2 * norm(row,1)^2`.
Alternating proximal gradient with backtracking minimizes the sum of squared
errors and these penalties. The problem is nonconvex. Inspect
`history.objective` and validate the hyperparameters independently.

For new samples, neighbor similarity is the product of view cosines, equal to
the cosine of the tensor products for nonzero vectors. A zero view yields zero
similarity. The implementation clips negative weights to zero and uses only
the global model if all weights vanish. It solves the weighted Weber problem
with modified Weiszfeld iterations in a latent metric reproducing Frobenius
distances between full coefficient tensors. `parts` exposes global and local
scores, local coefficients, neighbors, normalized weights and iteration counts.
Prediction retains the training features for neighbor search. The parameter
counts on the model exclude these features and workspace.

`test_mvmlpc` checks all core derivatives, objective descent, dense versus
implicit tensor contraction, metric and cosine identities, and Weber solutions
on tiny inputs. These checks validate the computation. They do not measure
generalization on a multi-view benchmark.
