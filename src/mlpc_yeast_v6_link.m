function [S,shared]=mlpc_yeast_v6_link(p,tt,pooled)
%MLPC_YEAST_V6_LINK A single pass over training-derived conditional links.
shared=p.offset+p.link.shrink*(tt+pooled);
S=shared;
for j=reshape(find(any(p.link.parents,1)),1,[])
    parent=p.link.parents(:,j);
    support=min(shared(:,parent),[],2)-min(p.offset(parent));
    S(:,j)=shared(:,j)+p.link.parentGain*support;
end
end
