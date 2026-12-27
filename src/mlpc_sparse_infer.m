function [S,H,parts]=mlpc_sparse_infer(pipeline,X)
%MLPC_SPARSE_INFER Scores and optional decisions from a frozen sparse model.
if size(X,2)~=pipeline.width||any(~isfinite(nonzeros(X)))
    error('MLPC:input','Wrong width or nonfinite features.');
end
[Q,N]=mlpc_features(X,pipeline.features);
if pipeline.map==3,Q=mlpc_laplace(N,pipeline.features.kernel);end
[S,parts]=mlpc_predict(pipeline.model,Q,N,5);
parts.offset=repmat(pipeline.offset,size(X,1),1);
if ~isempty(pipeline.prior)
    parts.offset=full(N*pipeline.prior);
elseif any(pipeline.unseen)
    % Cold-start labels are indistinguishable from each other. Use a
    % common bounded novelty estimate, with one pseudo-positive per fit.
    novelty=full((X~=0)*pipeline.rarity);
    novelty=(novelty./(1+novelty))/(pipeline.model.n+2);
    J=pipeline.unseen;
    parts.offset(:,J)=bsxfun(@minus,novelty,S(:,J));
end
S=S+parts.offset;
if nargout>1,H=mlpc_decide(S,pipeline.rule);end
end
