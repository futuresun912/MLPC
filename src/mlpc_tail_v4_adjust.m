function S=mlpc_tail_v4_adjust(p,X,S)
%MLPC_TAIL_V4_ADJUST Evidence-dependent shrinkage towards a low ceiling.
% Positive evidence moves scores below cap towards cap without clipping
% pairs into ties. Higher scores stay unchanged. All rows are independent.
B=sparse(X~=0);lengths=full(sum(B,2));
confidence=max([zeros(size(S,1),1),S(:,p.count>0)],[],2);
weight=bsxfun(@rdivide,full(B*p.tail),sqrt(max(1,lengths)));
S=S+max(0,p.cap-S).*(weight./(weight+p.cap/p.strength));
% No class-specific information exists for zero-positive training columns.
% Such columns share one bounded score, excluding their own score in
% the estimate of prediction confidence.
cold=p.count==0;
if any(cold)
    rare=sqrt(.1+full(B*p.rarity4));
    q=(rare./(rare+.05+confidence))/(p.model.n+2);
    S(:,cold)=repmat(q,1,nnz(cold));
end
end
