function [rows, patterns] = run_synthetic(csvfile, seeds, layout, trainer)
%RUN_SYNTHETIC Reconstruct ICDM 2023 Fig. 3 and audit recovery against truth.
%   rows = run_synthetic('results/synthetic.csv', 1:5);
%   [rows,patterns] = run_synthetic('', 1, 'figure');
%   rows = run_synthetic('', 1:5, 'nominal');
%
%   Synthetic responses are real, with one observation per individual.
%   'figure' uses the visible blocks and repeats the illustrated tridiagonal
%   support for unshown feature slices. 'nominal' adjusts two small rounding
%   discrepancies to match the text's 75%, ~67%, 75% within-group zeros.
%   These are reconstructions. Neither original draws nor all slices were
%   supplied. Each seed defines an independent dataset and an independent
%   random fit initialization shared by the two estimators.
%
%   For every seed and panel we compare Eq. 14 with a squared Frobenius
%   control (same data, ranks, lambdas, initialization and stopping rules).
%   The truth is used to generate observations and evaluate the returned
%   fits only. No latent alignment, masks or signs enter the training.
%
%   *_zero and *_group_zero are fractions of EXACT zero entries and rows.
%   *_support_f1 compares nonzero support after column alignment, and
%   *_magnitude_auc measures how well absolute values rank true nonzeros.
%   *_inactive_auc ranks truly inactive rows above active ones by smaller
%   fitted norm. Undefined AUC is NaN, e.g., when all groups are active.
%   probe_rel_rmse is the population RMSE ratio on fresh N(0,I) features
%   for the SAME individuals, against the noiseless response. No Monte Carlo
%   error. It measures the joint coefficient function, invariant to latent
%   basis changes. It does not test inductive prediction on unseen people.
%   Individual cores are not identifiable in general, even after permutation.
%   The optional fourth argument is used by run_continuation. It receives
%   only (X,Y,opt), returns fits and histories, and never sees true factors.

if nargin < 1 || isempty(csvfile), csvfile = ''; end
if nargin < 2 || isempty(seeds), seeds = 1:5; end
if nargin < 3 || isempty(layout), layout = 'figure'; end
if nargin < 4 || isempty(trainer), trainer = @mlpc_fit; end
if ~any(strcmp(layout, {'figure','nominal'}))
    error('MLPC:layout','Use figure or nominal.');
end
if ~isnumeric(seeds) || ~isreal(seeds) || ~isvector(seeds) || ...
        any(~isfinite(seeds) | seeds ~= fix(seeds) | seeds < 0 | seeds > 2^32-10001)
    error('MLPC:seed','Supply nonnegative integer seeds below 2^32-10000.');
end
prior = rng;
restore = onCleanup(@() rng(prior)); %#ok<NASGU>
rows = struct([]);
patterns = struct([]);
for seed = double(seeds(:))'
    for panel = 1:2
        [X,Y,T] = make_sample(seed, panel, layout);
        lam = [1e-3, 1e-8];
        opt = struct('r1',11,'r2',12,'lambda1',lam(panel),'lambda2',lam(panel), ...
            'p',3-panel,'q',3-panel,'max_iter',1000,'tol',1e-4, ...
            'seed',seed+10000,'mode','joint','init','random');
        estimators = {'exclusive','ridge'};
        for j = 1:2
            opt.penalty = estimators{j};
            if j == 2, opt.p = 2; opt.q = 2; end
            [models,histories] = trainer(X,Y,opt);
            for step = 1:numel(models)
                [r,P] = audit_fit(models(step),histories(step),X,Y,T,opt,seed,layout,panel);
                if numel(models) > 1
                    r.stage = step;
                    r.is_final = double(step==numel(models));
                end
                if isempty(rows), rows = r; else, rows(end+1) = r; end %#ok<AGROW>
                if nargout > 1
                    patterns(numel(rows)).truth = T;
                    patterns(numel(rows)).aligned = P;
                    patterns(numel(rows)).objective = histories(step).objective(:);
                end
            end
        end
    end
end
if ~isempty(csvfile), write_rows(csvfile,rows); end
end

function [r,P] = audit_fit(m,h,X,Y,T,opt,seed,layout,panel)
W = coefficient_matrix(m);
F = coefficient_matrix(T);
fit = apply_matrix(W,X);
obj = h.objective(:);
assert(all(isfinite(obj)) && all(isfinite(fit(:))),'Nonfinite synthetic fit.');
r = struct('seed',seed,'layout',layout,'panel',panel,'penalty',opt.penalty, ...
    'p',opt.p,'q',opt.q,'lambda',m.opt.lambda1,'iterations',h.n_iter, ...
    'objective_start',obj(1),'objective_end',obj(end), ...
    'increases',sum(diff(obj) > 1e-10*max(1,abs(obj(1:end-1)))), ...
    'train_rel_rmse',norm(fit-Y,'fro')/max(eps,norm(Y,'fro')), ...
    'probe_rel_rmse',norm(W-F,'fro')/max(eps,norm(F,'fro')));
% Align columns of the two endpoint cores and carry exactly
% those permutations through the middle core (no refitting).
ia = best_match(T.A,m.A);
ib = best_match(T.B,m.B);
C = reshape(m.C, size(X,2), opt.r1, opt.r2);
P = struct('A',m.A(:,ia),'B',m.B(:,ib), ...
           'C',reshape(C(:,ia,ib), size(X,2), []));
for key = {'A','B','C'}
    k = key{1};
    Z = P.(k);
    target = T.(k) ~= 0;
    support = Z ~= 0;
    inactive = ~any(target,2);
    r.([k '_truth_zero']) = mean(~target(:));
    r.([k '_zero']) = mean(~support(:));
    r.([k '_truth_group_zero']) = mean(inactive);
    r.([k '_group_zero']) = mean(~any(support,2));
    r.([k '_support_f1']) = 2*nnz(target & support) / max(1,nnz(target)+nnz(support));
    r.([k '_magnitude_auc']) = rank_auc(abs(Z(:)),target(:));
    r.([k '_inactive_auc']) = rank_auc(-sum(Z.^2,2),inactive);
end
end

function [X,Y,T] = make_sample(seed, panel, layout)
rng(seed,'twister');
n = 39; d = 40; l = 40;
block = floor((0:39)'/8);
ia = bsxfun(@plus,2*block,1:3);
ib = bsxfun(@plus,2*min(block,4-block),1:2);
ib = [ib,13-ib];
A = false(l,11); B = false(n+1,12);
for i = 1:40
    A(i,ia(i,:)) = true;
    B(i,ib(i,:)) = true;
end
band = abs(bsxfun(@minus,(1:11)',1:12));
C = repmat(reshape(band<=1,1,[]),d,1);
if strcmp(layout,'nominal')
    % 110 of 440 nonzeros and 33 of 132 per feature before group deletion.
    for i = randperm(l,10), A(i,ia(i,randi(3))) = false; end
    extra = find(band==2);
    for i = 1:d, C(i,extra(randi(numel(extra)))) = true; end
end
if panel == 2
    A([9:16 25:32],:) = false;
    B(17:24,:) = false;
end
T.A = A.*randn(size(A)); T.B = B.*randn(size(B)); T.C = C.*randn(size(C));
X = randn(n,d);
Y = apply_matrix(coefficient_matrix(T),X) + sqrt(0.01)*randn(n,l);
end

function W = coefficient_matrix(m)
% Construct only for the tiny synthetic audit. Each row of W stores the
% vectorized effective label-by-feature matrix for one individual.
d = size(m.C,1); a = size(m.A,2); b = size(m.B,2);
C = permute(reshape(m.C,d,a,b),[2 1 3]);
basis = reshape(m.A*reshape(C,a,[]),[],b);
W = bsxfun(@plus,m.B(1:end-1,:),m.B(end,:))*basis';
end

function Y = apply_matrix(W,X)
n = size(X,1); d = size(X,2);
Y = sum(bsxfun(@times,reshape(W,n,[],d),reshape(X,n,1,d)),3);
end

function idx = best_match(truth,estimate)
% Exact maximum absolute-cosine assignment using 2^r subsets (r <= 12).
T = bsxfun(@rdivide,truth,max(eps,sqrt(sum(truth.^2,1))));
P = bsxfun(@rdivide,estimate,max(eps,sqrt(sum(estimate.^2,1))));
score = abs(T'*P);
r = size(score,1); bits = 2.^(0:r-1);
states = (0:2^r-1)';
used = mod(floor(bsxfun(@rdivide,states,bits)),2)>0;
sizes = sum(used,2);
dp = -inf(2^r,1); dp(1) = 0;
choice = zeros(2^r,1);
for t = 1:r
    sel = find(sizes==t);
    prev = bsxfun(@minus,sel,bits);
    cand = bsxfun(@plus,reshape(dp(max(prev,1)),[],r),score(t,:));
    cand(~used(sel,:)) = -inf;
    [dp(sel),choice(sel)] = max(cand,[],2);
end
idx = zeros(1,r); state = 2^r;
for t = r:-1:1
    idx(t) = choice(state);
    state = state - bits(idx(t));
end
end

function a = rank_auc(scores,positive)
p = nnz(positive); n = numel(positive)-p;
if p==0 || n==0, a = NaN; return; end
[s,ix] = sort(scores(:));
ends = [find(diff(s)~=0);numel(s)];
starts = [1;ends(1:end-1)+1];
cum = [0;cumsum(double(positive(ix)))];
rank_sum = sum((cum(ends+1)-cum(starts)).*(starts+ends)/2);
a = (rank_sum-p*(p+1)/2)/(p*n);
end

function write_rows(csvfile,rows)
directory = fileparts(csvfile);
if ~isempty(directory) && ~isfolder(directory), mkdir(directory); end
[fid,msg] = fopen(csvfile,'w');
if fid < 0, error('MLPC:write','%s',msg); end
close_file = onCleanup(@() fclose(fid)); %#ok<NASGU>
names = fieldnames(rows);
fprintf(fid,'%s\n',strjoin(names',','));
for i = 1:numel(rows)
    for j = 1:numel(names)
        if j>1, fprintf(fid,','); end
        v = rows(i).(names{j});
        if ischar(v), fprintf(fid,'%s',v); else, fprintf(fid,'%.12g',v); end
    end
    fprintf(fid,'\n');
end
end
