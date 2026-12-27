function P=mlpc_transfer_graph(N,k)
%MLPC_TRANSFER_GRAPH Leave-self-out positive cosine interpolation.
% Training analogue of the first (weighted-mean) Weber iterate. A row
% without a positive neighbor contributes no local prediction.
% The eps denominator floor matches mlpc_predict for tiny cosine sums.
n=size(N,1);
if nargin<2,k=5;end
if n<2||~ismatrix(N)||~isreal(N)||any(~isfinite(nonzeros(N)))||...
        ~isnumeric(k)||~isreal(k)||~isscalar(k)||~isfinite(k)||k~=floor(k)||k<1
    error('MLPC:graph','Need finite training coordinates and positive integer k.');
end
N=double(N); k=min(n-1,k);
U=spdiags(1./max(eps,sqrt(full(sum(N.^2,2)))),0,n,n)*N;
idx=zeros(n,k);value=idx;
for first=1:256:n
    rows=first:min(first+255,n);
    S=full(U(rows,:)*U');
    i=(1:numel(rows))';
    S(sub2ind(size(S),i,rows'))=-Inf;
    for j=1:k
        [v,q]=max(S,[],2);
        idx(rows,j)=q; value(rows,j)=max(v,0);
        S(sub2ind(size(S),i,q))=-Inf;
    end
end
value=bsxfun(@rdivide,value,max(eps,sum(value,2)));
P=sparse(repmat((1:n)',k,1),idx(:),value(:),n,n);
end
