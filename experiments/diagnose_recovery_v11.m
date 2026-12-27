function records=diagnose_recovery_v11(records,patterns)
%DIAGNOSE_RECOVERY_V11 Post-hoc limits, assuming known A, B and C mask.
% For one sample i, columns of H_i are A(:,a) * (B(i,b)+B(end,b))
% over reachable mask edges (a,b). The observed labels depend on active C
% via these columns and scalar inner products with X(i,:). Their rank is
% at most rank(H_i). If every used edge spans all features and X has full
% row rank, all the inner products can be chosen independently. The sum
% of these ranks is then attained. For many independent probes spanning
% the features for every individual, each feature contributes the rank
% of its selected columns of the vertically stacked H_i matrices.
% No held-out truth or diagnostics are passed back to a fit.
assert(numel(records)==numel(patterns));
for i=1:numel(records)
    if i==1||records(i).seed~=records(i-1).seed||records(i).panel~=records(i-1).panel
        [z,one,fullRank,shared]=dimensions(patterns(i).truth);
    end
    records(i).true_active=z;
    records(i).single_rank_cap=one;
    records(i).full_probe_rank=fullRank;
    records(i).shared_mask=shared;
end
end

function [z,one,fullRank,shared]=dimensions(m)
r=size(m.A,2);s=size(m.B,2);n=size(m.B,1)-1;
mask=m.C~=0;z=nnz(mask);edge=find(any(mask,1));
assert(size(mask,2)==r*s && z>0);
[a,b]=ind2sub([r s],edge);
U=full(m.A(:,a));V=full(bsxfun(@plus,m.B(1:n,b),m.B(end,b)));
H=cell(n,1);
for i=1:n,H{i}=bsxfun(@times,U,V(i,:));end
one=sum(cellfun(@rank,H));G=vertcat(H{:});
[M,~,idx]=unique(full(mask(:,edge)),'rows');
shared=double(size(M,1)==1);
fullRank=0;
for i=1:size(M,1)
    fullRank=fullRank+nnz(idx==i)*rank(G(:,M(i,:)));
end
one=min(one,fullRank);
assert(one<=fullRank && fullRank<=z);
end
