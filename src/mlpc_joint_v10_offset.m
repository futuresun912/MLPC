function S=mlpc_joint_v10_offset(p,X,S)
%MLPC_JOINT_V10_OFFSET Common train-only novelty rule for sparse inputs.
% A cold label has no positive training examples. It receives exactly the
% same score as every other such label, with no label identity information.
if p.features.text && any(p.unseen)
    novelty=full((X~=0)*p.features.rarity)./max(.05,.05+max(S,[],2));
    S(:,p.unseen)=repmat(novelty./(1+novelty)/(p.model.n+2),1,nnz(p.unseen));
end
end
