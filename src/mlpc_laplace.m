function [Z,state]=mlpc_laplace(N,state)
%MLPC_LAPLACE Full Laplace feature map on unit directions, fit rows only.
N=bsxfun(@rdivide,N,max(sqrt(sum(N.^2,2)),eps));fit=~isfield(state,'centers');
if fit,state.centers=N;end
Q=state.centers;D=zeros(size(N,1),size(Q,1));
for j=1:size(N,2)
    D=D+abs(bsxfun(@minus,N(:,j),Q(:,j)'));
end
if fit,state.width=max(eps,median(D(:)));end
K=exp((-state.gamma/state.width)*D);
if fit,state.R=chol(K+1e-7*eye(size(K)));end
Z=[K/state.R,.2*ones(size(N,1),1)];
end
