function p=mlpc_cold_v7_fit(p,X,Y)
%MLPC_COLD_V7_FIT Model label cardinality and term attribution on training rows.
if ~any(p.count==0),return;end
B=sparse(X~=0);N=size(B,1);Z=full(double(Y));n=sum(Z,1);
assert(isequal(n,p.count) && p.model.n==N);
% Cardinality is predicted from a quadratic cosine kernel.
U=spdiags(1./max(eps,sqrt(full(sum(B,2)))),0,N,N)*B;
G=full(U*U').^2;
c.alpha=(G+.2*eye(N))\sum(Z,2);
c.index=U;
% Positive excess association with a known label.
df=full(sum(B,1))';
[i,j,w]=find(B'*Z);nj=n(:);nj=nj(j);
value=max(0,w-df(i).*nj/N)./sqrt((1+df(i)).*(1+nj));
c.tokens=sparse(i,j,value,size(X,2),numel(n));
c.best=max(c.tokens,[],2);
p.cold7=c;
end
