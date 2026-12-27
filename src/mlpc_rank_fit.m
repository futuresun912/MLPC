function [p,h]=mlpc_rank_fit(X,Y,opts)
%MLPC_RANK_FIT Rank-aware sparse ESTF with a training-only feature map.
%   A positive OPTS.cut splits a dense matrix into two kernel views.
%   The default cut=0 uses feature-presence statistics for text.
%   No calibration rows are consumed. See mlpc_rank_train for validation.
if nargin<3,opts=struct();end
o=struct('cut',0,'gamma',[4 4],'mix',.3,'smooth',.25,'weight',1,...
    'exponent',.5,'gain',1,'warm_lambda',1,'max_iter',4,'lambda1',.001,...
    'lambda2',.001,'local_scale',.1,'seed',17,'mode','joint','p',2,'q',2);
for key=fieldnames(opts)'
    if ~isfield(o,key{1}),error('MLPC:option','Unknown option %s.',key{1});end
    o.(key{1})=opts.(key{1});
end
Y=full(double(Y));[n,l]=size(Y);
if n~=size(X,1)||n<2||l<4||size(X,2)<1||any(Y(:)~=0 & Y(:)~=1)
    error('MLPC:shape','Expected binary labels, aligned rows and at least four labels.');
end
v=[o.cut o.mix o.smooth o.weight o.exponent o.gain o.warm_lambda];
if numel(v)~=7 || any(~isfinite(v)) || any(v<0) || any(v(2:5)>1) ||...
        o.warm_lambda<=0 || o.cut~=fix(o.cut) || o.cut>=size(X,2) ||...
        numel(o.gamma)~=2 || any(~isfinite(o.gamma(:)) | o.gamma(:)<=0)
    error('MLPC:option','Invalid map, gain or regularization option.');
end
state=struct('cut',o.cut,'gamma',o.gamma,'mix',[1-o.mix o.mix],'exponent',o.exponent);
t=rmfield(o,{'cut','gamma','mix','smooth','weight','exponent','gain'});
p=struct('options',o,'rule',[],'count',sum(Y,1),'offset',zeros(1,l));
if o.cut
    [Z,N,state]=mlpc_rank_map(X,state);
    p.offset=mean(Y,1);target=bsxfun(@minus,Y,p.offset);
    V=bsxfun(@rdivide,target,max(1e-12,sqrt(sum(target.^2,1))));
    M=(1-o.smooth)*eye(l)+o.smooth*(V'*V);
    % Label correlations enter only the ridge initialization.
    F=Z(:,1:n);
    t.init_global=[F'*((F*F'+o.warm_lambda*eye(n))\(target*M));zeros(1,l)];
else
    binary=sparse(X~=0);df=full(sum(binary,1))';
    pair=bsxfun(@rdivide,binary'*Y,sqrt(max(1,df)));
    pair=bsxfun(@rdivide,pair,sqrt(max(1,p.count)));
    state.weights=(1-o.weight)+o.weight*sqrt(max(pair,[],2));
    [Z,N,state]=mlpc_rank_map(X,state);
    target=Y;p.rarity=1./(.5+df);
    % Estimate novelty scale with a fixed-design leave-one-out ridge fit.
    % The vocabulary weights are held fixed at their training values.
    K=full(Z*Z');A=(K+o.warm_lambda*eye(n))\eye(n);
    t.init_global=full(Z'*(A*Y));
    loo=Y-bsxfun(@rdivide,A*Y,max(1e-12,diag(A)));
    novelty=full(binary*(1./max(.5,df-.5)))./max(.05,.05+max(loo,[],2));
    p.loc=mean(log1p(novelty));p.sd=max(.1,std(log1p(novelty)));
    p.adjust=o.gain*std(loo,0,1)./sqrt(max(1,p.count));
end
[p.model,h]=mlpc_sparse_fit(Z,target,N,t);
p.features=state;
end
