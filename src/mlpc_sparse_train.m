function [pipeline,h,validation,S]=mlpc_sparse_train(X,Y,Xval,Yval,opt)
%MLPC_SPARSE_TRAIN Train a constrained TT classifier from train/validation.
% OPT.map=1 original features, 2 Nyström RBF, 3 centered Laplace features.
% OPT.cold enables a feature-novelty fallback for labels unseen in sparse
% training data. OPT.prior is an optional D-by-L external linear offset.
% All other options are passed to mlpc_sparse_fit. Xval only calibrates.
if nargin<5,opt=struct();end
Y=full(double(Y)); Yval=full(double(Yval)); [n,l]=size(Y);
if isempty(Yval)||n~=size(X,1)||size(X,2)~=size(Xval,2)||...
        ~isequal(size(Yval),[size(Xval,1) l])||any(Y(:)~=0 & Y(:)~=1)||...
        any(Yval(:)~=0 & Yval(:)~=1)||any(~isfinite(nonzeros(X)))||any(~isfinite(nonzeros(Xval)))
    error('MLPC:inputs','Incompatible training and validation data.');
end
extra=struct('map',1,'cold',false,'prior',[],'gamma',4,'smooth',.25);
for key=fieldnames(extra)'
    k=key{1};
    if isfield(opt,k),extra.(k)=opt.(k);opt=rmfield(opt,k);end
end
if ~ismember(extra.map,1:3)||extra.gamma<=0||~isfinite(extra.gamma)||...
        ~isfinite(extra.smooth)||extra.smooth<0||extra.smooth>1||...
        (issparse(X)&&extra.map~=1)||(~issparse(X)&&extra.cold)
    error('MLPC:option','Incompatible feature settings.');
end
f=struct('bias',1,'text',issparse(X),'transform',extra.map);
if f.text,f.bias=.1;end
if extra.map==3,f.transform=1;end
[Z,N,f]=mlpc_features(X,f);
offset=zeros(1,l); prior=extra.prior;
target=Y; unseen=false(1,l); rarity=[];
if ~isempty(prior)
    if ~isequal(size(prior),[size(X,2) l])||~issparse(X)||extra.cold
        error('MLPC:prior','A sparse-input D-by-L prior cannot be combined with novelty.');
    end
    target=Y-full(N*prior);
elseif extra.cold
    unseen=~any(Y,1);rarity=1./(.5+full(sum(X~=0,1))');
elseif extra.map==3
    % Training-centered target and warm start on a full Laplace kernel.
    % Label correlation affects only the initialization. Updates minimize
    % the original squared loss on centered labels.
    offset=mean(Y,1);target=bsxfun(@minus,Y,offset);
    [Z,f.kernel]=mlpc_laplace(N,struct('gamma',extra.gamma));
    V=bsxfun(@rdivide,target,max(1e-12,sqrt(sum(target.^2,1))));
    mix=(1-extra.smooth)*eye(l)+extra.smooth*(V'*V);
    if ~isfield(opt,'warm_lambda'),opt.warm_lambda=.2;end
    opt.init_global=[Z(:,1:n)'*((Z(:,1:n)*Z(:,1:n)'+opt.warm_lambda*eye(n))\(target*mix));zeros(1,l)];
end
[m,h]=mlpc_sparse_fit(Z,target,N,opt);
pipeline=struct('width',size(X,2),'features',f,'model',m,'offset',offset,...
    'prior',prior,'unseen',unseen,'rarity',rarity,'map',extra.map,'rule',[]);
S=mlpc_sparse_infer(pipeline,Xval);
[rule,~,validation]=mlpc_calibrate(Y,S,Yval);pipeline.rule=rule;
% Validation averages the four benchmark metrics plus label AUC. The
% label AUC has double weight to guard against rare-label loss.
a=validation.auc_label;
if ~isfinite(a),a=validation.auc;end
pipeline.quality=(validation.acc+validation.macro+validation.micro+validation.auc+2*a)/6;
end
