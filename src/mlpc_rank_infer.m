function [S,H,parts]=mlpc_rank_infer(p,X)
%MLPC_RANK_INFER Return inductive scores and frozen decisions per query.
% A common novelty score breaks ties for completely unseen labels.
[Z,N]=mlpc_rank_map(X,p.features);
[S,parts]=mlpc_predict(p.model,Z,N,5);
parts.offset=repmat(p.offset,size(X,1),1);
if ~p.options.cut
    novelty=full((X~=0)*p.rarity)./max(.05,.05+max(S,[],2));
    z=min(3,max(-3,(log1p(novelty)-p.loc)/p.sd));
    parts.offset=z*p.adjust;
    unseen=p.count==0;
    v=(novelty./(1+novelty))/(p.model.n+2);
    if any(unseen),parts.offset(:,unseen)=bsxfun(@minus,v,S(:,unseen));end
end
S=S+parts.offset;
if nargout>1
    H=[];
    if ~isempty(p.rule),H=mlpc_decide(S,p.rule);end
end
end
