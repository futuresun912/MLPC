function [p,h]=fit_v3(name,split,block)
%FIT_V3 Train the V3 benchmark recipe on training and validation rows only.
% [p,h]=fit_v3('emotions',1,'main'); [S,H]=predict_v3(p,Xnew);
% Does not read saved prediction or result files.
root=fileparts(fileparts(mfilename('fullpath')));
if nargin<2,split=1;end
if nargin<3,block='main';end
assert(isscalar(split)&&ismember(split,1:5)&&any(strcmp(block,{'main','extra','fresh'})));
assert(any(strcmp(name,{'birds','emotions','genbase','medical','rcv1s2','yeast'})));
folder=fullfile(root,'protocol');
if ~strcmp(block,'main'),folder=fullfile(folder,block);end
P=dlmread(fullfile(folder,[name '.csv']),',');
d=load(fullfile(root,'data',[name '.mat']),'X','Y');n=size(d.X,1);
assert(isequal(sort(P,1),repmat((1:n)',1,5)));
I=P(1:round(.6*n),split);J=P(round(.6*n)+1:round(.8*n),split);
X=d.X(I,:);Y=d.Y(I,:);Q=d.X(J,:);V=d.Y(J,:);clear d
if any(strcmp(name,{'genbase','medical','yeast'}))
    plan=rank_shortlist_v3(name,'joint',16+split);
    [p,h]=mlpc_rank_train(X,Y,Q,V,plan);
    p.recipe='rank';return
end
c=mlpc_shortlist(name);score=-Inf;mode='global';
if strcmp(name,'rcv1s2'),mode='joint';end
for i=1:size(c,1)
    a=c(i,:);
    opt=struct('map',a(1),'warm_lambda',a(2),'lambda1',a(3),'lambda2',a(4),'max_iter',a(5),...
        'local_scale',a(6),'cold',logical(a(7)),'seed',16+split,'gamma',a(9),'mode',mode);
    [candidate,trace]=mlpc_sparse_train(X,Y,Q,V,opt);
    if candidate.quality>score
        anchor=candidate;h=trace;score=candidate.quality;
    end
end
if strcmp(name,'rcv1s2')
    p=anchor;p.recipe='sparse';
else
    [p,h.personalization]=mlpc_residual_train(anchor,X,Y,Q,V);
    p.recipe='adaptive';
end
end
