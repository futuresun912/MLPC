function [model,history] = mvmlpc_fit(X,Y,options)
%MVMLPC_FIT Section VII, multiview personalized TT regression, p=q=2.
% X{v} is N x Dv, Y is N x L. Only training data belong here.
% Example: [m,h]=mvmlpc_fit(X,Y,struct('rank',[4 6 5],'seed',1));
if nargin<3, options = struct(); end
[X,n,d] = mv_views(X); V = numel(X);
if ~(isnumeric(Y)||islogical(Y)) || ~isreal(Y) || isempty(Y) || ...
        ~ismatrix(Y) || size(Y,1)~=n || any(~isfinite(nonzeros(Y)))
    error('MVMLPC:labels','Y must be a finite real matrix with N rows.');
end
Y = full(double(Y)); L = size(Y,2);
cfg = struct('rank',[min(6,L),repmat(6,1,V)],'lambda1',1e-3, ...
    'lambda2',1e-3,'maxIter',100,'tol',1e-4,'k',5,'seed',1);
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
r = double(cfg.rank(:)');
state = rng; restore = onCleanup(@() rng(state)); %#ok<NASGU>
rng(double(cfg.seed),'twister');
F = cell(1,V+2);
F{1} = randn(L,r(1))/sqrt(r(1));
for v = 1:V
    % Scale initialization to the typical view norm. No feature rescaling at test.
    scale = max(norm(X{v},'fro')/sqrt(n),1e-6);
    F{v+1} = randn(d(v),r(v)*r(v+1))/(sqrt(r(v+1))*scale);
end
F{end} = [0.1*randn(n,r(end));randn(1,r(end))];
lambda = [cfg.lambda2 repmat(cfg.lambda1,1,V) cfg.lambda2];
penalty = @(z) sum(sum(abs(z),2).^2);
pen = lambda.*cellfun(penalty,F);
history.objective = zeros(cfg.maxIter+1,1);
history.objective(1) = mvmlpc_loss(X,Y,F,r)+sum(pen);
history.steps = zeros(cfg.maxIter,V+2);
steps = nan(1,V+2);
for iter = 1:cfg.maxIter
    for j = 1:V+2
        [f,grad] = mvmlpc_loss(X,Y,F,r);
        old = F{j}; g = grad{j};
        if isnan(steps(j))
            t = min(1,norm(old,'fro')/max(1e-12,norm(g,'fro')));
        else
            t = min(1e6,1.5*steps(j));
        end
        accepted = false;
        for bt = 1:60
            candidate = mv_prox(old-t*g,t*lambda(j));
            F{j} = candidate;
            fn = mvmlpc_loss(X,Y,F,r);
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
