function [p,h]=mlpc_yeast_v4(X,Y,Q,V,seed)
%MLPC_YEAST_V4 Sparse MLPC on leave-one-out kernel regression features.
% Two views use columns 1:79 and 80:103 in the MULAN Yeast matrix.
% The fixed eight kernel channels share a single sparse TT predictor.
% The validation labels select only the decision threshold rule.
if nargin<5,seed=17;end
if isempty(Q) || size(Q,1)~=size(V,1) || size(V,2)~=size(Y,2) || any(V(:)~=0 & V(:)~=1)
    error('MLPC:yeast','Expected an aligned binary validation set.');
end
Y=full(double(Y)); [Z,N,p.features]=mlpc_yeast_v4_map(X,struct(),Y);
p.offset=mean(Y,1);p.gain=.1;p.scale=.25;p.rule=[];
opt=struct('seed',seed,'warm_lambda',size(Z,1)*p.scale^2,...
    'lambda1',.01,'lambda2',.001,'local_scale',.1,'max_iter',1);
[p.model,h]=mlpc_sparse_fit([Z*p.scale,.2*ones(size(Z,1),1)],Y-p.offset,N,opt);
S=mlpc_yeast_v4_infer(p,Q);
[p.rule,~,m]=mlpc_calibrate(Y,S,V);
a=m.auc_label;if ~isfinite(a),a=m.auc;end
p.quality=(m.acc+m.auc+m.macro+m.micro+2*a)/6;
h.validation=m;
end
