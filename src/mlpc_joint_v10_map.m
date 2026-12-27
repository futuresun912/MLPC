function [Z,N,f]=mlpc_joint_v10_map(X,f,Y,gamma)
%MLPC_JOINT_V10_MAP Training-only representation for all three TT modes.
% With Y, fit columns, units and kernel factor or vocabulary weights.
% Without Y, apply a frozen map to a query batch.
fit=nargin>=3;
if nargin<4,gamma=2;end
if fit
    f=struct('text',issparse(X),'width',size(X,2),'bounded',~all(any(Y,2)));
end
if ~isreal(X)||~ismatrix(X)||size(X,2)~=f.width||any(~isfinite(nonzeros(X)))
    error('MLPC:jointMap','Expected a finite real matrix of the fitted width.');
end
if f.text
    if fit
        B=sparse(X~=0);df=full(sum(B,1))';
        A=bsxfun(@rdivide,B'*Y,sqrt(max(1,df)));
        A=bsxfun(@rdivide,A,sqrt(max(1,sum(Y,1))));
        f.rank=struct('cut',0,'weights',sqrt(max(A,[],2)),'exponent',.5);
        f.rarity=1./(.5+df);
    end
    [Z,N,f.rank]=mlpc_rank_map(X,f.rank);
else
    if fit,f.base=struct('text',false,'transform',1,'bias',0);end
    [~,U,f.base]=mlpc_features(X,f.base);
    if f.bounded,U=tanh(U);end
    N=bsxfun(@rdivide,U,max(1e-10,sqrt(sum(U.^2,2))));
    if fit,f.centers=N;f.gamma=gamma;end
    G=exp(f.gamma*(N*f.centers'-1));
    if fit,f.R=chol(G+1e-5*eye(size(G,1)));end
    Z=[G/f.R,.25*ones(size(G,1),1)];
end
end
