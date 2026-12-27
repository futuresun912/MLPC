function [S,H,parts]=mlpc_local_v4_infer(p,X)
%MLPC_LOCAL_V4_INFER One anchored TT predictor, one calibrated rule.
% parts.local includes both the shared change in scale and the transferred
% sample channels. Inspect parts.personal to isolate only sample channels.
if p.local_gain==0
    [S,H,parts]=mlpc_sparse_infer(p,X);
    if nargout>2
        parts.sharedAdjustment=zeros(size(S));parts.personal=parts.local;
    end
    return
end
if size(X,2)~=p.width||~isreal(X)||any(~isfinite(nonzeros(X)))
    error('MLPC:input','Wrong width or nonfinite features.');
end
[Z,N]=mlpc_features(X,p.features);
m=p.model;
G=(Z*m.C(:,1:m.labels)*m.B(end,1))*m.A';
if any(p.unseen)
    novelty=full((X~=0)*p.rarity);
    G(:,p.unseen)=repmat((novelty./(1+novelty))/(m.n+2),1,nnz(p.unseen));
end
U=mlpc_local_v4_map(N,G,p.local_map);
[S,parts]=mlpc_predict(m,Z,U,5);
% Cold labels share a feature-novelty prediction, as in the anchor.
parts.offset=zeros(size(S));
if any(p.unseen)
    parts.offset(:,p.unseen)=G(:,p.unseen)-parts.globalScores(:,p.unseen);
    parts.local(:,p.unseen)=0;
    S(:,p.unseen)=G(:,p.unseen);
end
if nargout>2
    parts.sharedAdjustment=bsxfun(@times,full(Z*m.C(:,1:m.labels))*m.A',parts.Bquery(:,1));
    parts.sharedAdjustment(:,p.unseen)=0;
    parts.personal=parts.local-parts.sharedAdjustment;
end
H=mlpc_decide(S,p.rule);
end
