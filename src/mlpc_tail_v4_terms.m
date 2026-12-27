function p=mlpc_tail_v4_terms(p,X,Y)
%MLPC_TAIL_V4_TERMS Build token evidence on the same rows as the TT fit.
assert(size(X,1)==p.model.n && isequal(full(sum(Y,1)),p.count));
B=sparse(X~=0);df=full(sum(B,1))';Y=full(double(Y));
% Keep the positive part of the excess joint count under independence.
% Normalize by the marginal counts with one pseudo-count and shrink
% frequent labels. Only observed term/label pairs may receive weight.
[i,j,w]=find(B'*Y);f=p.count(:);m=f(j);
a=max(0,w-df(i).*m/size(X,1))./sqrt((df(i)+1).*(m+1).*max(1,m));
p.tail=sparse(i,j,a,size(X,2),size(Y,2));
p.rarity4=1./(1+df);p.cap=.1;p.strength=10;
end
