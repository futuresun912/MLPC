function [p,h]=mlpc_personal_fit(X,Y,Q,V,opt,calibrateGain)
% Shared linear fit. V8 retains its original validation and prediction path.
fast=false;
if calibrateGain&&isfield(opt,'fastWeber')
    fast=opt.fastWeber;opt=rmfield(opt,'fastWeber');
    if ~islogical(fast)||~isscalar(fast)
        error('MLPC:personal','fastWeber must be a logical scalar.');
    end
end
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
if calibrateGain
    m.fastWeber=fast;
    [~,q,pool]=mlpc_predict(m,val,NV,5);
    [m.personalGain,S,h.validation_mse]=mlpc_gain_v9(q.globalScores,q.local,pool,V);
    h.gain=m.personalGain;
else
    S=mlpc_predict(m,val,NV,5);
end
[rule,quality]=mlpc_calibrate(Y,S,V);
p=struct('width',size(X,2),'features',cfg,'model',m,'rule',rule,'validation_score',quality);
end
