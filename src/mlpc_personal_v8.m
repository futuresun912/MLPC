function [p,h]=mlpc_personal_v8(X,Y,Q,V,opt)
%MLPC_PERSONAL_V8 Fit an inductive linear TT with leave-self-out transfer.
% [p,h]=mlpc_personal_v8(X,Y,Xval,Yval,opt); [scores,H]=mlpc_infer(p,Xnew)
% opt has the mlpc_sparse_fit fields, including mode, transfer and seed.
% Without opt the default is a joint model. The validation set only
% calibrates the decision rule. The Table III benchmark uses fit_v7.
if nargin<5,opt=struct();end
if size(X,2)~=size(Q,2)||size(Y,2)~=size(V,2)||size(Q,1)~=size(V,1)||...
        isempty(V)||~isreal(Q)||any(~isfinite(nonzeros(Q)))||...
        any(Y(:)~=0 & Y(:)~=1)||any(V(:)~=0 & V(:)~=1)
    error('MLPC:personal','Provide aligned training and validation matrices and binary targets.');
end
Y=full(double(Y));V=full(double(V));
cfg=struct('bias',1,'text',issparse(X),'transform',1);
if cfg.text,cfg.bias=.1;end
if ~isfield(opt,'transfer'),opt.transfer=.35;end
if ~isfield(opt,'warm_lambda')
    if cfg.text,opt.warm_lambda=.25;else,opt.warm_lambda=100;end
end
[Z,N,cfg]=mlpc_features(X,cfg);[val,NV]=mlpc_features(Q,cfg);
[m,h]=mlpc_sparse_fit(Z,Y,N,opt);
m.fixedWeber=true;
if ~strcmp(m.opt.mode,'global')
    [centers,G]=mlpc_weber_geometry(m);
    m.weberCache=struct('centers',centers,'gram',G);
end
[rule,quality]=mlpc_calibrate(Y,mlpc_predict(m,val,NV,5),V);
p=struct('width',size(X,2),'features',cfg,'model',m,'rule',rule,'validation_score',quality);
end
