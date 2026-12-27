function S=mlpc_tail_v6_adjust(p,X,raw)
%MLPC_TAIL_V6_ADJUST Score known classes and estimate shared novelty.
% Evidence for any familiar class can explain a low TT score. Use both
% confidence and excess token co-occurrence to rank unexplained examples.
S=mlpc_tail_v6_seen(p,X,raw);
cold=p.count==0;
if ~any(cold),return;end
B=sparse(X~=0);n=size(B,1);d=size(B,2);
confidence=max([zeros(n,1),raw(:,~cold)],[],2);
match=max(full(B*p.excess),[],2);
rarity=sqrt(.1+full(B*p.rarity4));
R=B*spdiags(p.idf,0,d,d);
R=spdiags(1./max(eps,sqrt(full(sum(R.^2,2)))),0,n,n)*R;
for a=1:256:n
    J=a:min(a+255,n);
    [sim,idx]=max(full(R(J,:)*p.index'),[],2);
    w=sim.^3;
    rarity(J)=rarity(J)./(1+p.extraLabels(idx).*w./(.01+w));
end
evidence=sqrt(.05+confidence).*(.05+match).^.65;
q=rarity./(rarity+evidence)/(p.model.n+2);
S(:,cold)=repmat(q,1,nnz(cold));
end
