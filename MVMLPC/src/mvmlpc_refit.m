function [m,h]=mvmlpc_refit(X,Y,Q,V,user)
%MVMLPC_REFIT Freeze validation decisions, then fit on all development rows.
% For the balanced decision rule pass struct('balance',true). Supply training
% views and validation views only. The caller keeps the test set separate.
if nargin<5,user=struct();end
if nargout>1
    [base,first]=mvmlpc_train(X,Y,Q,V,user);
else
    base=mvmlpc_train(X,Y,Q,V,user);
end
o=base.opt;rule=base.rule;gain=base.gain;
clear base
[Z,sample]=mv_refit_views(X,Q);
[D,~]=mv_design(Z,[full(double(Y));full(double(V))],sample,o);
[m,h]=mv_train(D,o);
m.gain=gain;m.rule=rule;
if nargout>1,h.initial_fit=first;end
end
