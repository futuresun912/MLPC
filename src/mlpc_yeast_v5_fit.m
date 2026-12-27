function [p,h]=mlpc_yeast_v5_fit(X,Y,seed)
%MLPC_YEAST_V5_FIT Train the feature map and TT without any calibration.
if nargin<3,seed=17;end
Y=full(double(Y)); [Z,N,p.features]=mlpc_yeast_v5_map(X,struct(),Y);
p.offset=mean(Y,1);p.gain=.1;p.scale=.25;p.rule=[];
opt=struct('seed',seed,'warm_lambda',2*size(Z,1)*p.scale^2,...
    'lambda1',.01,'lambda2',.001,'local_scale',.1,'max_iter',1);
[p.model,h]=mlpc_sparse_fit([Z*p.scale,.2*ones(size(Z,1),1)],Y-p.offset,N,opt);
p.recipe='yeast5';
end
