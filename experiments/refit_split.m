function [pipeline,h,metrics]=refit_split(name,split,track,folder)
%REFIT_SPLIT Refit a previously selected configuration and calibration rule.
% [pipeline,h,metrics]=refit_split('birds',1,'linear');
% The model returned by this function works directly with mlpc_infer.
% Candidate selection reads validation logs only. Test records are never
% loaded from results. A third output requests a new held-out evaluation.
if nargin<3, track='linear'; end
root=fileparts(fileparts(mfilename('fullpath')));
if nargin<4, folder=fullfile(root,'results','main'); end
assert(any(strcmp(name,{'birds','emotions','genbase','medical','rcv1s2','yeast'})));
assert(isscalar(split)&&ismember(split,1:5)&&any(strcmp(track,{'linear','extended'})));
data=load(fullfile(root,'data',[name '.mat']),'X','Y'); n=size(data.X,1);
P=dlmread(fullfile(root,'protocol',[name '.csv']),',');
I=P(1:round(.6*n),split); V=P(round(.6*n)+1:round(.8*n),split);
log=dlmread(fullfile(folder,sprintf('%s_%d_validation.csv',name,split)),',');
if strcmp(track,'linear'), log=log(log(:,2)==1,:); end
[~,best]=max(log(:,14)); c=log(best,:);
opt=struct('r1',c(3),'r2',c(4),'lambda1',c(5),'lambda2',c(6),'warm_lambda',c(7),...
    'max_iter',c(15),'seed',16+split);
features=struct('bias',1,'text',issparse(data.X),'transform',c(2));
if features.text, features.bias=.1; end
[pipeline,h]=mlpc_train(data.X(I,:),data.Y(I,:),data.X(V,:),data.Y(V,:),opt,features);
if nargout>2
    T=P(round(.8*n)+1:end,split);
    [S,H]=mlpc_infer(pipeline,data.X(T,:));
    metrics=mlpc_metrics(data.Y(T,:),S,H);
end
end
