function [p,h,previous]=mlpc_yeast_v6(X,Y,Q,V,seed)
%MLPC_YEAST_V6 Sparse kernel TT with pooled and label-implication evidence.
% Validation labels affect only decision calibration and reported metrics.
% The optional third output reuses the identical V5 model and feature map.
if nargin<5,seed=17;end
if isempty(Q) || size(Q,1)~=size(V,1) || size(V,2)~=size(Y,2) || any(V(:)~=0 & V(:)~=1)
    error('MLPC:yeast','Expected an aligned binary validation set.');
end
[p,h]=mlpc_yeast_v6_fit(X,Y,seed);
[S,~,~,base]=mlpc_yeast_v6_infer(p,Q);
h.scores=S;
[p,h.validation]=calibrate(p,full(double(Y)),S,V);
if nargout>2
    previous=rmfield(p,'link');
    previous.recipe='yeast5';
    previous=calibrate(previous,full(double(Y)),base,V);
end
end

function [p,m]=calibrate(p,Y,S,V)
[p.rule,~,m]=mlpc_calibrate(Y,S,V);
a=m.auc_label;if ~isfinite(a),a=m.auc;end
p.quality=(m.acc+m.auc+m.macro+m.micro+2*a)/6;
end
