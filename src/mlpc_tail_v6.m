function [p,h,previous]=mlpc_tail_v6(X,Y,Q,V,seed)
%MLPC_TAIL_V6 Fit a single data-only rank TT with count-dependent evidence.
% The optional third output computes the matched V5 validation control.
if nargin<5,seed=17;end
if ~issparse(X),error('MLPC:tail','Expected a sparse term matrix.');end
if nargout>2
    [previous,h,old,raw]=mlpc_tail_v5(X,Y,Q,V,seed);
else
    plan=rank_shortlist_v3('medical','joint',seed);
    [q,h,sel]=mlpc_rank_train(X,Y,Q,V,plan);
    old=mlpc_tail_v4_terms(q,X,Y);
    raw=sel.validation(:,:,sel.choice);
    h.log=sel.log;h.choice=sel.choice;
end
p=mlpc_tail_v5_terms(old,X,Y);
p.excess=old.tail;p.recipe='tail6';
h.rankScores=raw; % Optional V7 calibration reuses these same unadjusted scores.
h.scores=mlpc_tail_v6_adjust(p,Q,raw);
[p.rule,~,m]=mlpc_calibrate(Y,h.scores,V);
a=m.auc_label;if ~isfinite(a),a=m.auc;end
p.quality=(m.acc+m.auc+m.macro+m.micro+2*a)/6;
h.validation=m;
end
