function U=mlpc_joint_v11_map(X,p)
%MLPC_JOINT_V11_MAP Local cosine map, with all statistics learned on Xtrain.
if p.features.text
    [~,U]=mlpc_rank_map(X,p.features.rank);
else
    [~,U]=mlpc_features(X,p.features.base);
    U=tanh(U);
    if ~isempty(p.anchor.salience),U=bsxfun(@times,U,p.anchor.salience);end
end
n=size(U,1);
U=spdiags(1./max(1e-12,sqrt(full(sum(U.^2,2)))),0,n,n)*U;
end
