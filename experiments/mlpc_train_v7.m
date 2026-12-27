function [p,h,previous]=mlpc_train_v7(name,X,Y,Q,V,seed)
%MLPC_TRAIN_V7 One calibrated fit per split. V6 shares the very same TT.
% Inputs are training features and labels X,Y and validation pairs Q,V.
if nargin<6,seed=17;end
[p,h]=mlpc_train_v6(name,X,Y,Q,V,seed);
if nargout>2,previous=p;end
if ~strcmp(name,'medical'),return;end
h.previousScores=h.scores;
p=mlpc_tail_v7_setup(p,X,Y);
h.scores=mlpc_tail_v7_adjust(p,Q,h.rankScores,h.previousScores);
[p.rule,~,m]=mlpc_calibrate(Y,h.scores,V);
a=m.auc_label;if ~isfinite(a),a=m.auc;end
p.quality=(m.acc+m.auc+m.macro+m.micro+2*a)/6;
h.validation=m;
end
