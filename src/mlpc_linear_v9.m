function [p,h,search]=mlpc_linear_v9(X,Y,Q,V,seed)
%MLPC_LINEAR_V9 Joint linear (2,2) ESTF with training-only support checks.
%   [P,H,LOG]=mlpc_linear_v9(Xtrain,Ytrain,Xval,Yval,seed)
%   [S,D]=mlpc_infer(P,Xtest)
% Each attempt calls unmodified mlpc_fit with a ridge/PCA warm start.
% No mask, coefficient threshold, extra score or nonlinear feature map.
% LOG columns are lambda1, lambda2, iterations, within-active zero fractions
% for A/B/C, and total shortfall from the repository's engineering targets.
if nargin<5, seed=17; end
Y=full(double(Y)); V=full(double(V));
if size(X,1)~=size(Y,1)||size(X,2)~=size(Q,2)||size(Q,1)~=size(V,1)||...
        size(V,2)~=size(Y,2)||isempty(V)||~any(Y(:))||...
        any(Y(:)~=0 & Y(:)~=1)||any(V(:)~=0 & V(:)~=1)
    error('MLPC:linear','Expected paired features and binary targets.');
end
cfg=struct('text',issparse(X),'transform',1,'bias',.1);
r=size(Y,2);
if cfg.text
    s=6;warm=.25;cap=7;pairs=[.5 .5;.8 .8];
    if size(X,2)>10000
        % Screen the core inputs only. Cosine search uses all columns.
        % Weight positive-feature mass by the inverse root class count.
        association=bsxfun(@rdivide,full(double(X)'*Y),sqrt(1+sum(Y,1)));
        [~,idx]=sort(max(association,[],2),'descend');
        cfg.selected=sort(idx(1:1536));
        clear association
        s=4;cap=3;pairs=[1 1];
    end
    [Z,N,state]=mlpc_features(X,cfg);
else
    % Scale standardized features and the bias by 1/10 before fitting.
    % mlpc_features applies its usual +/-6 clipping AFTER this rescaling.
    [~,~,state]=mlpc_features(X,cfg);
    state.scale=10*state.scale;
    [Z,N]=mlpc_features(X,state);
    s=10;warm=2.5;cap=35;
    pairs=[1.5 1.5;.1 6;.05 10;.3 4];
    if r<=8,pairs=pairs([2 3 4 1],:);end
end
opt=struct('r1',r,'r2',s,'seed',seed,'max_iter',cap,'tol',1e-4,...
    'mode','joint','p',2,'q',2,'neighbor_x',N,'penalty','exclusive',...
    'warm_lambda',warm);
search=zeros(size(pairs,1),7);
best=Inf;
for j=1:size(pairs,1)
    opt.lambda1=pairs(j,1);opt.lambda2=pairs(j,2);
    [m,trace]=mlpc_fit(Z,Y,opt);
    assert(all(isfinite(trace.objective))&&...
        all(diff(trace.objective)<=1e-10*max(1,trace.objective(1))));
    z=cellfun(@zero_fraction,{m.A,m.B,m.C});
    gap=sum(max(0,[.75 2/3 .75]-z));
    search(j,:)=[pairs(j,:) trace.n_iter z gap];
    if gap<best
        best=gap;model=m;h=trace;index=j;
    end
    if gap<=1e-12,break;end
end
search=search(1:j,:);
% Only the threshold rule is fitted on validation rows.
model.fixedWeber=true;
[W,M]=mlpc_features(Q,state);
S=mlpc_predict(model,W,M,5);
[rule,quality]=mlpc_calibrate(Y,S,V);
p=struct('width',size(X,2),'features',state,'model',model,'rule',rule,...
    'validation_score',quality,'index',index);
end

function z=zero_fraction(core)
% A completely zero core has no active group and earns no support credit.
active=nnz(any(core,2));
if active==0,z=0;else,z=1-nnz(core)/(active*size(core,2));end
end
