function [p,h]=fit_v4(name,split,block)
%FIT_V4 One model per dataset and holdout, without saved results.
% [p,h]=fit_v4('emotions',1,'v4'); [S,H]=predict_v4(p,Xnew);
if nargin<2,split=1;end
if nargin<3,block='v4';end
root=fileparts(fileparts(mfilename('fullpath')));
assert(ismember(name,{'birds','emotions','genbase','medical','yeast','rcv1s2'}));
data=load(fullfile(root,'data',[name '.mat']),'X','Y');
[I,J]=v4_split(name,split,block,size(data.X,1));
[p,h]=mlpc_train_v4(name,data.X(I,:),data.Y(I,:),data.X(J,:),data.Y(J,:),16+split);
end
