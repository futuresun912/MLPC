function p=mlpc_tail_v5_terms(p,X,Y)
%MLPC_TAIL_V5_TERMS Fit a positive joint log-lift correction on training rows.
% Uses token presence only. No annotation metadata or label names enter.
assert(size(X,1)==p.model.n && isequal(full(sum(Y,1)),p.count));
B=sparse(X~=0);df=full(sum(B,1))';Y=full(double(Y));
[i,j,w]=find(B'*Y);f=p.count(:);m=f(j);
expected=df(i).*m/size(X,1);
a=w.*max(0,log((.1+w)./(.1+expected)))./((df(i)+.1).^.3.*(1+m).^.7);
p.tail=sparse(i,j,a,size(X,2),size(Y,2));
p.rarity4=1./(1+df);p.cap=.1;p.strength=10;
if any(f==0)
    p.idf=double(df>0)./(df+.5).^.3;
    R=B*spdiags(p.idf,0,numel(df),numel(df));
    p.index=spdiags(1./max(eps,sqrt(full(sum(R.^2,2)))),0,size(B,1),size(B,1))*R;
    p.extraLabels=max(0,sum(Y,2)-1);
end
end
