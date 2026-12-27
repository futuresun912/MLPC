function [scores,labels]=mlpc_terms_infer(p,X,S)
%MLPC_TERMS_INFER Apply a frozen diagnostic to raw text rows and rank scores.
% S must come from the corresponding 60% rank fit. Confident predictions
% discount unsupported rare labels. Only fixed lexical links contribute
% direct evidence. These scores are for the benchmark only.
if size(X,2)~=p.width || ~isequal(size(S),[size(X,1),numel(p.scale)]) || ...
        any(~isfinite(nonzeros(X))) || any(~isfinite(S(:)))
    error('MLPC:terms','Invalid features or scores.');
end
scores=S-p.discount*max(S,[],2)*p.scale;
if p.gain>0
    scores=scores+p.gain*full(sparse(X~=0)*p.words);
end
if nargout>1
    labels=[];if ~isempty(p.rule),labels=mlpc_decide(scores,p.rule);end
end
end
