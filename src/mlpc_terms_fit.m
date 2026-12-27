function p=mlpc_terms_fit(X,Y)
%MLPC_TERMS_FIT Auxiliary Medical diagnostic with a fixed external lexicon.
% Requires the original MULAN Medical ARFF column order. This comparison
% uses the V2 token associations unchanged. They are external supervision.
% Call on the same 60% training subset as the rank model. The smoothing
% adds one supporting observation to each listed token-code association.
P=mlpc_term_prior();
Y=full(double(Y));
if ~isequal(size(P),[size(X,2),size(Y,2)]) || isempty(X) || ...
        size(X,1)~=size(Y,1) || any(Y(:)~=0 & Y(:)~=1) || any(~isfinite(nonzeros(X)))
    error('MLPC:terms','Expected finite Medical features and aligned binary targets.');
end
B=sparse(X~=0);
matched=B'*Y;
df=full(sum(B,1))';
p.words=sparse(P.*bsxfun(@rdivide,1+matched,1+df));
p.scale=1./sqrt(1+sum(Y,1));
p.width=size(P,1);
p.gain=.1;p.discount=.03;p.rule=[];
end
