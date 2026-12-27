function [model,history] = mvmlpc_fit(X,Y,options)
%MVMLPC_FIT Section VII, multiview personalized TT regression, p=q=2.
% X{v} is N x Dv, Y is N x L. Only training data belong here.
% Example: [m,h]=mvmlpc_fit(X,Y,struct('rank',[4 6 5],'seed',1));
% options.cache (default true) reuses contractions within a sweep.
% Set false to execute the original all-gradient reference implementation.
% options.initial optionally contains the effective starting cores, in the
% same order and shapes as model.cores. The penalty and update are unchanged.
if nargin<3, options = struct(); end
[X,n,d] = mv_views(X); V = numel(X);
if ~(isnumeric(Y)||islogical(Y)) || ~isreal(Y) || isempty(Y) || ...
        ~ismatrix(Y) || size(Y,1)~=n || any(~isfinite(nonzeros(Y)))
    error('MVMLPC:labels','Y must be a finite real matrix with N rows.');
end
Y = full(double(Y)); L = size(Y,2);
cfg = struct('rank',[min(6,L),repmat(6,1,V)],'lambda1',1e-3, ...
    'lambda2',1e-3,'maxIter',100,'tol',1e-4,'k',5,'seed',1,'cache',true,'initial',[]);
if ~isstruct(options) || ~isscalar(options)
    error('MVMLPC:options','Options must be a scalar structure.');
end
names = fieldnames(options);
for i = 1:numel(names)
    key = names{i};
    if ~isfield(cfg,key), error('MVMLPC:options','Unknown option %s.',key); end
    cfg.(key) = options.(key);
end
validateattributes(cfg.rank,{'numeric'},{'real','vector','numel',V+1,'positive','integer','finite'});
for key = {'lambda1','lambda2','tol'}
    validateattributes(cfg.(key{1}),{'numeric'},{'real','scalar','nonnegative','finite'});
end
for key = {'k','maxIter'}
    validateattributes(cfg.(key{1}),{'numeric'},{'real','scalar','positive','integer','finite'});
end
validateattributes(cfg.seed,{'numeric'},{'real','scalar','integer','nonnegative','<=',2^32-1});
validateattributes(cfg.cache,{'logical'},{'scalar'});
r = double(cfg.rank(:)');
state = rng; restore = onCleanup(@() rng(state)); %#ok<NASGU>
rng(double(cfg.seed),'twister');
if isempty(cfg.initial)
    F = cell(1,V+2);
    F{1} = randn(L,r(1))/sqrt(r(1));
    for v = 1:V
        % Scale initialization to the typical view norm. No feature rescaling at test.
        scale = max(norm(X{v},'fro')/sqrt(n),1e-6);
        F{v+1} = randn(d(v),r(v)*r(v+1))/(sqrt(r(v+1))*scale);
    end
    F{end} = [0.1*randn(n,r(end));randn(1,r(end))];
else
    if ~iscell(cfg.initial)||numel(cfg.initial)~=V+2
        error('MVMLPC:initial','Expected a core for each view and both endpoints.');
    end
    F = reshape(cfg.initial,1,[]);
    height = [L,d,n+1];width = [r(1),r(1:end-1).*r(2:end),r(end)];
    for j=1:V+2
        Z=F{j};
        if ~isnumeric(Z)||~isreal(Z)||~isequal(size(Z),[height(j),width(j)])||...
                any(~isfinite(nonzeros(Z)))
            error('MVMLPC:initial','Invalid starting core %d.',j);
        end
        F{j}=full(double(Z));
    end
    cfg.initial=[];
end
lambda = [cfg.lambda2 repmat(cfg.lambda1,1,V) cfg.lambda2];
penalty = @(z) sum(sum(abs(z),2).^2);
pen = lambda.*cellfun(penalty,F);
history.objective = zeros(cfg.maxIter+1,1);
history.objective(1) = mvmlpc_loss(X,Y,F,r)+sum(pen);
history.steps = zeros(cfg.maxIter,V+2);
steps = nan(1,V+2);
for iter = 1:cfg.maxIter
    if cfg.cache
        % The sweep moves left to right. At block j the right-hand cores
        % are still untouched. Keep their contractions from the start.
        U = bsxfun(@plus,F{end}(1:n,:),F{end}(end,:));
        [P,H,T] = mv_contract(X,F,r,U);
        E = P-Y;
    end
    for j = 1:V+2
        old = F{j};
        if cfg.cache
            f = sum(E(:).^2);
            g = block_gradient(E,X,F,r,H,T,j);
        else
            [f,grad] = mvmlpc_loss(X,Y,F,r);
            g = grad{j};
        end
        if isnan(steps(j))
            t = min(1,norm(old,'fro')/max(1e-12,norm(g,'fro')));
        else
            t = min(1e6,1.5*steps(j));
        end
        accepted = false;
        for bt = 1:60
            candidate = mv_prox(old-t*g,t*lambda(j));
            F{j} = candidate;
            if cfg.cache
                [trial,changed] = block_prediction(X,F,r,H,T,j,n);
                residual = trial-Y;
                fn = sum(residual(:).^2);
            else
                fn = mvmlpc_loss(X,Y,F,r);
            end
            pn = lambda(j)*penalty(candidate);
            delta = candidate-old;
            major = f+sum(g(:).*delta(:))+sum(delta(:).^2)/(2*t);
            if isfinite(fn) && fn<=major+1e-12*max(1,f) && fn+pn<=f+pen(j)
                accepted = true; break;
            end
            t = t/2;
        end
        if ~accepted
            F{j} = old; fn = f; pn = pen(j);
        else
            history.steps(iter,j) = t;
            if cfg.cache
                E = residual;
                if j>1 && j<=V+1, T{j-1} = changed; end
            end
        end
        pen(j) = pn; steps(j) = t;
    end
    history.objective(iter+1) = fn+sum(pen);
    rel = abs(history.objective(iter)-history.objective(iter+1))/ ...
          max(eps,history.objective(iter));
    if rel<=cfg.tol, break; end
end
history.steps = history.steps(1:iter,:);
history.objective = history.objective(1:iter+1);
history.iterations = iter;
history.relativeChange = rel;
model.cores = F;
model.ranks = r;
model.dimensions = d;
model.views = X;
model.options = cfg;
model.metric = mv_metric(F,r);
model.parameterCount = sum(cellfun(@numel,F));
model.denseParameterCount = L*prod(double(d))*(n+1);
model.effectiveNonzeros = cellfun(@nnz,F);
end

function g = block_gradient(E,X,F,r,H,T,j)
% Only the requested block needs a gradient. The updated left factors
% must be used with the current residual even after a rejected trial.
n = size(E,1);
if j==1
    g = 2*E'*H{1};
    return
end
left = 2*E*F{1};
for v = 1:j-2
    a = reshape(left,n,r(v),1);
    left = reshape(sum(bsxfun(@times,T{v},a),2),n,r(v+1));
end
if j==numel(F)
    g = [left;sum(left,1)];
else
    paired = bsxfun(@times,reshape(left,n,r(j-1),1),reshape(H{j},n,1,r(j)));
    g = X{j-1}'*reshape(paired,n,r(j-1)*r(j));
end
end

function [P,changed] = block_prediction(X,F,r,H,T,j,n)
% Retain the same sequence of inner products as mv_contract. Install a
% changed feature product only when the majorization check accepts it.
changed = [];
if j==numel(F)
    h = bsxfun(@plus,F{end}(1:n,:),F{end}(end,:));
else
    h = H{j};
end
for v = min(numel(X),j-1):-1:1
    if v==j-1
        changed = reshape(full(X{v}*F{j}),n,r(v),r(v+1));
        Z = changed;
    else
        Z = T{v};
    end
    h = reshape(sum(bsxfun(@times,Z,reshape(h,n,1,r(v+1))),3),n,r(v));
end
P = h*F{1}';
end
