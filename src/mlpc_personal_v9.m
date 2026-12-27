function [p,h]=mlpc_personal_v9(X,Y,Q,V,opt)
%MLPC_PERSONAL_V9 Calibrate the contrast between a Weber code and its pool.
% [p,h]=mlpc_personal_v9(Xtrain,Ytrain,Xval,Yval,opt)
% [scores,labels,parts]=mlpc_infer(p,Xnew)
% Fits the V8 transfer objective once. Only the gain and decision rule use
% validation labels. opt.fastWeber optionally enables the native fixed loop.
if nargin<5,opt=struct();end
[p,h]=mlpc_personal_fit(X,Y,Q,V,opt,true);
end
