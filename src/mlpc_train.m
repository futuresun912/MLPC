function [pipeline,history,validation]=mlpc_train(X,Y,Xval,Yval,options,features)
%MLPC_TRAIN Fit a complete preprocessing / ESTF / calibration pipeline.
% Matrices have samples in rows. Pass opt fields from mlpc_fit; neighbor
% features are supplied by preprocessing. Xval and Yval are calibration only.
% features.transform=1 for linear MLPC or 2 for an optional feature map.
if nargin<5, options=struct(); end
if nargin<6
    features=struct('text',issparse(X),'bias',1,'transform',1);
    if features.text, features.bias=.1; end
end
if isfield(features,'scale')||isfield(options,'neighbor_x')
    error('MLPC:pipeline','Pass unfitted feature settings; neighbor features are automatic.');
end
if size(Xval,2)~=size(X,2)||size(Yval,2)~=size(Y,2)||size(Xval,1)~=size(Yval,1)||...
        isempty(Yval)||any(Y(:)~=0 & Y(:)~=1)||any(Yval(:)~=0 & Yval(:)~=1)
    error('MLPC:pipeline','Provide compatible matrices and binary targets.');
end
if ~isfield(options,'warm_lambda')
    options.warm_lambda=100;
    if features.text, options.warm_lambda=.25;
    elseif features.transform==2, options.warm_lambda=.1; end
end
[Z,N,state]=mlpc_features(X,features);
[Q,U]=mlpc_features(Xval,state);
options.neighbor_x=N;
[model,history]=mlpc_fit(Z,Y,options);
S=mlpc_predict(model,Q,U);
[rule,quality,validation]=mlpc_calibrate(full(double(Y)),S,Yval);
pipeline=struct('width',size(X,2),'features',state,'model',model,'rule',rule,...
    'validation_score',quality);
end
