function [p,h,validation]=refit_sparse(name,split,track,folder,protocol)
%REFIT_SPARSE Reproduce a single V2 fit using only the selected configuration.
% [p,h]=refit_sparse('emotions',1); [scores,labels]=mlpc_sparse_infer(p,X);
% No saved test prediction or private validation MAT is required.
root=fileparts(fileparts(mfilename('fullpath')));
if nargin<3,track='sparse';end
if nargin<4,folder=fullfile(root,'results','v2');end
if nargin<5,protocol=fullfile(root,'protocol');end
assert(any(strcmp(name,{'birds','emotions','genbase','medical','rcv1s2','yeast'})));
assert(isscalar(split)&&ismember(split,1:5)&&any(strcmp(track,{'linear','sparse','terms'})));
f=fopen(fullfile(folder,[name '.csv']),'r');assert(f>=0);
cleanup=onCleanup(@()fclose(f)); %#ok<NASGU>
header=strsplit(fgetl(f),',');selected=0;
while ~feof(f)
    line=fgetl(f);if ~ischar(line)||isempty(line),continue;end
    cols=strsplit(line,',');
    if strcmp(cols{1},name)&&str2double(cols{2})==split&&strcmp(cols{3},track)
        values=cell2struct(cols,header,2);selected=selected+1;
    end
end
assert(selected==1,'No unique selected configuration for this track.');
getnum=@(key)str2double(values.(key));
o=struct('map',getnum('map'),'warm_lambda',getnum('warm'),'lambda1',getnum('lambda1'),...
    'lambda2',getnum('lambda2'),'max_iter',getnum('limit'),'local_scale',getnum('local_scale'),...
    'cold',logical(getnum('cold')),'gamma',getnum('gamma'),'seed',16+split);
if getnum('term_weight')>0,o.prior=getnum('term_weight')*mlpc_term_prior();end
data=load(fullfile(root,'data',[name '.mat']),'X','Y');n=size(data.X,1);
P=dlmread(fullfile(protocol,[name '.csv']),',');I=P(1:round(.6*n),split);V=P(round(.6*n)+1:round(.8*n),split);
[p,h,validation]=mlpc_sparse_train(data.X(I,:),data.Y(I,:),data.X(V,:),data.Y(V,:),o);
end
