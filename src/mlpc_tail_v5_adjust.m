function S=mlpc_tail_v5_adjust(p,X,S)
%MLPC_TAIL_V5_ADJUST Rank low scores while leaving confident scores intact.
B=sparse(X~=0);lengths=full(sum(B,2));
confidence=max([zeros(size(S,1),1),S(:,p.count>0)],[],2);
weight=bsxfun(@rdivide,full(B*p.tail),sqrt(max(1,lengths)).*(.6+confidence));
S=S+max(0,p.cap-S).*(weight./(weight+p.cap/p.strength));
% A zero-training-positive column has no distinctive token estimate.
% Use a common rarity score discounted for explicitly multilabel neighbors.
cold=p.count==0;
if any(cold)
    rare=sqrt(.1+full(B*p.rarity4));
    n=size(B,1);d=size(B,2);R=B*spdiags(p.idf,0,d,d);
    R=spdiags(1./max(eps,sqrt(full(sum(R.^2,2)))),0,n,n)*R;
    for a=1:256:n
        J=a:min(a+255,n);
        [sim,idx]=max(full(R(J,:)*p.index'),[],2);
        w=sim.^3;
        rare(J)=rare(J)./sqrt(1+p.extraLabels(idx).*w./(.01+w));
    end
    q=(rare./(rare+.05+confidence))/(p.model.n+2);
    S(:,cold)=repmat(q,1,nnz(cold));
end
end
