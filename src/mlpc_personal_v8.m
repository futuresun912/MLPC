function [p,h]=mlpc_personal_v8(X,Y,Q,V,opt)
%MLPC_PERSONAL_V8 Fit an inductive linear TT with leave-self-out transfer.
% [p,h]=mlpc_personal_v8(X,Y,Xval,Yval,opt); [scores,H]=mlpc_infer(p,Xnew)
% opt has the mlpc_sparse_fit fields, including mode, transfer and seed.
% Without opt the default is a joint model. The validation set only
% calibrates the decision rule. The Table III benchmark uses fit_v7.
if nargin<5,opt=struct();end
[p,h]=mlpc_personal_fit(X,Y,Q,V,opt,false);
end
