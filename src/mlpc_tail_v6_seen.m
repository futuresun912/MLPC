function S=mlpc_tail_v6_seen(p,X,S)
%MLPC_TAIL_V6_SEEN Leave unseen labels unchanged for a separate fallback.
% p uses mlpc_tail_v5_terms. X contains raw term counts, S rank TT scores.
% With one or two positives, shared words can arise from another label.
% Weight their evidence by the query's average smoothed inverse frequency.
B=sparse(X~=0);
len=max(1,full(sum(B,2)));
seen=p.count>0;
few=seen & p.count<=2;
confidence=max([zeros(size(S,1),1),S(:,seen)],[],2);
ev=bsxfun(@rdivide,full(B*p.tail),sqrt(len));
weight=bsxfun(@rdivide,ev,.6+confidence);
if any(few)
    density=(.1+full(B*p.rarity4))./len;
    weight(:,few)=bsxfun(@times,ev(:,few),5*density);
end
S=S+max(0,p.cap-S).*(weight./(weight+p.cap/p.strength));
end
