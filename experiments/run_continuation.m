function [rows, patterns] = run_continuation(csvfile, seeds, layout)
%RUN_CONTINUATION Exploratory synthetic stress test, separate from Fig. 3.
%   rows = run_continuation('results/continuation.csv',1:5);
%   finals = rows([rows.is_final]==1);
%
%   A rotated spectral initialization and decreasing penalties can make
%   sparse structure easier to optimize. This is an additional experiment.
%   Each matched pair uses exactly the same initial cores. No ground-truth
%   factors, supports, test examples or known group counts enter the fit.
%   A pilot at lambda=100 produced an all-zero predictor for panel (b).
%   Here the same fixed schedule starts at 10 for all seeds and penalties.
%   Each path uses at most 1000 outer iterations and always ends at the
%   paper's lambda. No intermediate stage is selected by recovery scores.
%   Objective values are comparable within a stage, not across lambdas.
%   See run_synthetic for the generator, recovery metrics and limitations.
if nargin < 1, csvfile = ''; end
if nargin < 2, seeds = 1:5; end
if nargin < 3, layout = 'figure'; end
if nargout > 1
    [rows,patterns] = run_synthetic(csvfile,seeds,layout,@fit_path);
else
    rows = run_synthetic(csvfile,seeds,layout,@fit_path);
end
end

function [models,histories] = fit_path(X,Y,opt)
% The initialization depends on the observations and ranks, not the penalty.
opt.initial = spectral_start(X,Y,opt);
lambda = [10 1 0.1 0.01 0.001];
if opt.lambda1 < lambda(end), lambda(end+1) = opt.lambda1; end
budget = opt.max_iter;
models = struct([]); histories = struct([]);
for t = 1:numel(lambda)
    opt.lambda1 = lambda(t); opt.lambda2 = lambda(t);
    if t == 1
        opt.max_iter = 300;
    elseif t == numel(lambda)
        opt.max_iter = budget;
    else
        opt.max_iter = 100;
    end
    [m,h] = mlpc_fit(X,Y,opt);
    budget = budget - h.n_iter;
    if t == 1
        models = m; histories = h;
    else
        models(t) = m;
        histories(t) = h;
    end
    opt.initial = struct('A',m.A,'B',m.B,'C',m.C);
end
end

function start = spectral_start(X,Y,opt)
% Varimax rotation of empirical label loadings. Resolve arbitrary SVD signs
% through the subsequent stabilized basis projection, without oracle labels.
[n,l] = size(Y); r = opt.r1; s = opt.r2;
[~,S,V] = svd(Y,'econ');
U = V(:,1:r)*S(1:r,1:r)/sqrt(n);
R = eye(r);
for t = 1:60
    A = U*R;
    G = A.^3 - bsxfun(@times,A,sum(A.^2,1)/l);
    [F,~,T] = svd(U'*G,'econ');
    R1 = F*T';
    step = norm(R1-R,'fro');
    R = R1;
    if step<1e-7, break; end
end
A = U*R;
A = bsxfun(@rdivide,A,max(sqrt(sum(A.^2,1)),eps));
Z = (Y*A)/(A'*A+1e-7*eye(r));
% A common channel plus exchangeable local channels. A dual ridge solve
% initializes C from the rowwise Kronecker design without building it.
rng(opt.seed,'twister');
B = randn(n+1,s)/sqrt(s);
B(n+1,:) = 0; B(n+1,1) = 1;
D = bsxfun(@plus,B(1:n,:),B(n+1,:));
K = (X*X').*(D*D');
Q = (K+0.1*mean(diag(K))*eye(n))\Z;
C = X'*reshape(bsxfun(@times,Q,reshape(D,n,1,s)),n,r*s);
start = struct('A',A,'B',B,'C',C);
end
