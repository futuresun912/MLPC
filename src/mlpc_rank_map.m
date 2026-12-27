function [Z,N,state]=mlpc_rank_map(X,state)
%MLPC_RANK_MAP Transform raw rows using only fit-time data and statistics.
% A sparse vocabulary uses association-weighted partial length scaling.
% Dense features use a sum of Laplace kernels over two disjoint views.
% Distance tiles keep temporary memory linear in the number of centers.
X=double(X); training=~isfield(state,'width');
if training,state.width=size(X,2);end
if size(X,2)~=state.width || ~isreal(X) || any(~isfinite(nonzeros(X)))
    error('MLPC:input','Expected finite real features with the fitted column count.');
end
if ~state.cut
    N=sparse(X)*spdiags(state.weights,0,state.width,state.width);
    norms=max(1e-12,sqrt(full(sum(N.^2,2))));
    N=spdiags(norms.^(-state.exponent),0,size(X,1),size(X,1))*N;
    if training
        state.keep=find(any(N,1));
        state.scale=max(1e-12,norm(N,'fro')/sqrt(size(N,1)));
    end
    Z=[N(:,state.keep)/state.scale,.1*ones(size(X,1),1)];
    return
end
K=0; N=[]; cols={1:state.cut,state.cut+1:state.width};
for j=1:2
    U=full(X(:,cols{j}));
    U=bsxfun(@rdivide,U,max(1e-12,sqrt(sum(U.^2,2))));
    if training,state.centers{j}=U;end
    V=state.centers{j};D=zeros(size(U,1),size(V,1));
    for i=1:48:size(U,1)
        ids=i:min(i+47,size(U,1));b=size(V,1);
        if training,b=ids(end);end
        tile=zeros(numel(ids),b);
        for k=1:size(V,2)
            tile=tile+abs(bsxfun(@minus,U(ids,k),V(1:b,k)'));
        end
        D(ids,1:b)=tile;
        if training,D(1:b,ids)=tile';end
    end
    if training,state.band(j)=max(1e-10,median(D(:)));end
    K=K+state.mix(j)*exp((-state.gamma(j)/state.band(j))*D);
    N=[N,sqrt(state.mix(j))*U]; %#ok<AGROW>
end
if training,state.R=chol(K+1e-7*eye(size(K)));end
Z=[K/state.R,.2*ones(size(X,1),1)];
end
