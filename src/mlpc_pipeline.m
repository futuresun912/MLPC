function [p,info]=mlpc_pipeline(X,Y,Q,V,method,name,seed)
%MLPC_PIPELINE Train one pipeline without test rows. Predict via compile_v11.
% p=mlpc_pipeline(X,Y,Q,V) uses unmasked linear (2,2) ESTF.
% p=mlpc_pipeline(X,Y,Q,V,'exclusive') uses dense starts and group checks.
% p=mlpc_pipeline(X,Y,Q,V,'joint') uses V11 local-intercept transfer.
% p=mlpc_pipeline(X,Y,Q,V,'extended','medical') uses the benchmark recipe.
% p=mlpc_pipeline(X,Y,Q,V,'refit','medical') freezes choices then uses [X;Q].
% Use the named recipes only on data in their original column order.
if nargin<5,method='linear';end
if nargin<6,name='';end
if nargin<7,seed=17;end
if isstring(method)&&isscalar(method),method=char(method);end
if isstring(name)&&isscalar(name),name=char(name);end
validateattributes(seed,{'numeric'},{'real','finite','integer','scalar','nonnegative','<=',2^32-1});
if isempty(X)||isempty(Q)||size(X,1)~=size(Y,1)||size(Q,1)~=size(V,1)||...
        size(X,2)~=size(Q,2)||size(Y,2)~=size(V,2)||issparse(X)~=issparse(Q)||...
        any(Y(:)~=0&Y(:)~=1)||any(V(:)~=0&V(:)~=1)||~isreal(X)||~isreal(Q)||...
        any(~isfinite(nonzeros(X)))||any(~isfinite(nonzeros(Q)))
    error('MLPC:pipeline','Need real, aligned features and binary targets for both sets.');
end
old=rng;guard=onCleanup(@()rng(old)); %#ok<NASGU>
switch method
    case 'linear'
        [p,~,attempts]=mlpc_linear_v9(X,Y,Q,V,seed);
    case 'exclusive'
        [p,trace]=mlpc_penalty_v11(X,Y,Q,V,'p22',seed);
        attempts=[[trace.ratio]' [trace.feasible]'];
    case 'joint'
        p=mlpc_joint_v11(X,Y,Q,V,seed);attempts=[];
    case {'extended','refit'}
        if ~ismember(name,{'birds','emotions','genbase','medical','rcv1s2','yeast'})
            error('MLPC:pipeline','An extended model needs one of the six benchmark names.');
        end
        p=mlpc_train_v7(name,X,Y,Q,V,seed);attempts=[];
        if strcmp(method,'refit')
            p=refit_v10(name,[X;Q],[Y;V],p,seed);
        end
    otherwise
        error('MLPC:pipeline','Use linear, exclusive, joint, extended or refit.');
end
if nargout>1
    if strcmp(method,'joint')
        % These structural zeros describe the packed representation.
        [A,B,C]=mlpc_joint_v11_cores(p);c={A,B,C};
    else
        c={p.model.A,p.model.B,p.model.C};
    end
    active=cellfun(@(u)nnz(any(u,2)),c);
    widths=cellfun(@(u)size(u,2),c);
    zerosWithin=1-cellfun(@nnz,c)./max(1,widths.*active);
    zerosWithin(active==0)=0;
    info=struct('structural',strcmp(method,'joint'),'allGroups',all(active==cellfun(@(u)size(u,1),c)),...
        'method',method,'selectedOn',size(Q,1),'fitRows',p.model.n,...
        'seed',seed,'search',attempts,'activeRows',active,...
        'totalRows',cellfun(@(u)size(u,1),c),'within',zerosWithin,...
        'budgetMet',all(zerosWithin>=[.75,2/3,.75]-1e-12));
end
end
