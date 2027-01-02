function [N,T,P,U]=mv_grid_counts(S,V,grid,force)
%MV_GRID_COUNTS Confusion counts for one increasing grid shared by all labels.
% Each entry contributes to a prefix of thresholds. Count its last passing
% threshold once, then recover all prefixes in reverse order. Ties pass.
[n,d]=size(S); grid=reshape(grid,1,[]); k=numel(grid);
if exist('OCTAVE_VERSION','builtin')
    last=lookup(grid,S);
else
    last=discretize(S,[-Inf grid Inf])-1;
end
if force
    % The first maximum is always selected. It either passes the threshold
    % itself or is the fallback in a row with no passing labels.
    [~,best]=max(S,[],2);
    last((1:n)'+n*(best-1))=k;
end
% A final disposable bin receives entries that miss even the first cut.
bin=k-last;
[N,T]=counts((1:n)'+n*bin,V,n,k);
[P,U]=counts((1:d)+d*bin,V,d,k);
end

function [total,hits]=counts(index,V,rows,k)
sz=[rows*(k+1),1];
total=accumarray(index(:),1,sz);
hits=accumarray(index(:),V(:),sz);
total=reshape(total,rows,k+1);
hits=reshape(hits,rows,k+1);
total=fliplr(cumsum(total(:,1:k),2));
hits=fliplr(cumsum(hits(:,1:k),2));
end
