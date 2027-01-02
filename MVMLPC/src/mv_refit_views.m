function [views,sample]=mv_refit_views(X,Q)
%MV_REFIT_VIEWS Append validation rows without changing the fitted view type.
% In lift mode sparse matrices denote word counts. A mixed concatenation
% can silently convert a dense view to sparse and change its feature map.
X=mv_views(X);Q=mv_views(Q);
views=cell(size(X));sample=cell(size(X));
for j=1:numel(X)
    if issparse(X{j}),q=sparse(Q{j});else,q=full(Q{j});end
    views{j}=[X{j};q];
    sample{j}=X{j}(1,:);
end
end
