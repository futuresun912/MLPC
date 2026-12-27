function [p,h]=mlpc_joint_v10(X,Y,Q,V,mode,seed,recipe)
%MLPC_JOINT_V10 Fixed representation and transfer training for Fig. 4.
%   [p,h]=mlpc_joint_v10(Xtrain,Ytrain,Xval,Yval,'joint',17);
%   [scores,decisions]=mlpc_joint_v10_infer(p,Xtest);
% Mode can also be 'global' or 'local'. All three use the same training
% map, recipe and threshold grid. No validation or test rows enter the map.
% A seventh argument is reserved for replaying the historical pilot grid.
if nargin<5,mode='joint';end
if nargin<6,seed=17;end
if ~any(strcmp(mode,{'joint','local','global'}))||...
        size(X,1)~=size(Y,1)||size(Y,2)<4||size(X,1)<2||...
        size(Q,1)~=size(V,1)||size(Q,2)~=size(X,2)||size(Y,2)~=size(V,2)||...
        isempty(V)||any(Y(:)~=0&Y(:)~=1)||any(V(:)~=0&V(:)~=1)
    error('MLPC:joint','Need a valid mode, aligned data and binary targets.');
end
Y=full(double(Y));V=full(double(V));
% gamma for dense kernels, warm ridge, transfer, lambda2, local scale, cap
grid=[2 .3 .35 .001 .25 8;2 .3 .35 .03 .25 8;2 .3 .65 .03 .25 8;2 .3 .65 .15 .25 8;...
       1 .5 .35 .03 .25 8;1 .5 .65 .15 .25 8;1 1 .5 .1 .5 14;2 1 .5 .1 .5 14];
if nargin<7
    if issparse(X),recipe=7;
    elseif ~all(any(Y,2)),recipe=4;
    else,recipe=5;
    end
end
w=grid(recipe,:);
[Z,N,f]=mlpc_joint_v10_map(X,[],Y,w(1));
[W,M]=mlpc_joint_v10_map(Q,f);
opt=struct('mode',mode,'max_iter',w(6),'warm_lambda',w(2),'transfer',w(3),...
    'seed',seed,'lambda1',.001,'lambda2',w(4),'local_scale',w(5));
[m,h]=mlpc_sparse_fit(Z,Y,N,opt);m.fixedWeber=true;
if ~strcmp(mode,'global')
    [centers,G]=mlpc_weber_geometry(m);
    m.weberCache=struct('centers',centers,'gram',G);
end
[~,q,pool]=mlpc_predict(m,W,M);
[m.personalGain,S,h.mse]=mlpc_gain_v9(q.globalScores,q.local,pool,V);
p=struct('features',f,'model',m,'unseen',~any(Y,1),'recipeID',recipe);
S=mlpc_joint_v10_offset(p,Q,S);
[p.rule,p.quality,h.validation]=mlpc_calibrate(Y,S,V);
h.scores=S;h.common=q.globalScores;h.local=q.local;h.pool=pool;
end
