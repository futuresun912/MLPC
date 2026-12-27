function [p,h,old,raw]=mlpc_tail_v5(X,Y,Q,V,seed)
%MLPC_TAIL_V5 Compare two low-score corrections on one frozen rank TT.
% Validation never changes the training counts. Prefer the simpler map on ties.
if nargin<5,seed=17;end
[old,h,raw]=mlpc_tail_v4(X,Y,Q,V,seed);
old.recipe='tail4';
p=mlpc_tail_v5_terms(old,X,Y);
S=mlpc_tail_v5_adjust(p,Q,raw);
[p.rule,~,z]=mlpc_calibrate(Y,S,V);
auc=z.auc_label;if ~isfinite(auc),auc=z.auc;end
p.quality=(z.acc+z.auc+z.macro+z.micro+2*auc)/6;
p.recipe='tail5';
h.tail.quality=[old.quality,p.quality];
h.tail.validation=cat(3,mlpc_tail_v4_adjust(old,Q,raw),S);
h.tail.rules={old.rule,p.rule};
if p.quality<=old.quality,p=old;end
end
