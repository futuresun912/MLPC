function [p,h]=mlpc_yeast_v5(X,Y,Q,V,seed)
%MLPC_YEAST_V5 Sparse MLPC on leave-one-out kernel regression features.
% Two views use columns 1:79 and 80:103 in the MULAN Yeast matrix.
% Kernel channels, adaptive neighborhoods and interactions share a sparse TT.
% The validation labels select only the decision threshold rule.
if nargin<5,seed=17;end
if isempty(Q) || size(Q,1)~=size(V,1) || size(V,2)~=size(Y,2) || any(V(:)~=0 & V(:)~=1)
    error('MLPC:yeast','Expected an aligned binary validation set.');
end
[p,h]=mlpc_yeast_v5_fit(X,Y,seed);
S=mlpc_yeast_v5_infer(p,Q);
[p.rule,~,m]=mlpc_calibrate(Y,S,V);
a=m.auc_label;if ~isfinite(a),a=m.auc;end
p.quality=(m.acc+m.auc+m.macro+m.micro+2*a)/6;
h.validation=m;
end
