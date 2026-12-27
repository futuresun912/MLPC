function diagnostics=diagnose_recovery_v9(rows,patterns)
%DIAGNOSE_RECOVERY_V9 Post-fit support ambiguity on Fig. 3 draws only.
% Ordinary, full-support F1 and the two V8 permutation expectations are
% unchanged. Permutations move B-indexed slices of C within equal learned
% B support groups, with A, B and endpoint alignment fixed. The standard
% deviation is over these permutations for each fit. It is neither a
% standard error over seeds nor evidence that every shuffle preserves Y.
%
% For the rank calculation, allow all d coefficients on each edge seen
% in at least one fitted feature slice. This can include fitted zeros.
% Endpoints are fixed. Conditional on full row rank X (almost surely for
% these Gaussian draws), X times each free d-vector spans R^n. Thus at
% sample i the attainable responses span just the columns of A reachable
% via a nonzero entry of B(i,:)+B(end,:), independently across samples.
% An edge is redundant if deleting it alone leaves this space unchanged
% at every sample. The required re-fit can change probe predictions and
% penalties. Multiple redundant edges need not be jointly removable.
diagnostics=diagnose_recovery_v8(rows,patterns);
for k=1:numel(rows)
    m=patterns(k).aligned;t=patterns(k).truth;
    d=size(m.C,1);r=size(m.A,2);s=size(m.B,2);
    L=double(reshape(t.C~=0,d*r,s));
    R=double(reshape(m.C~=0,d*r,s));
    scale=2/(nnz(L)+nnz(R));
    [~,~,group]=unique(double(m.B~=0)','rows');
    variance=0;
    for g=1:max(group)
        use=group==g; width=nnz(use);
        if width<=1,continue;end
        % Variance of a uniformly permuted diagonal sum of a matrix
        % is its doubly centered squared Frobenius norm divided by n-1.
        P=eye(width)-ones(width)/width;
        K=L(:,use)'*R(:,use);
        variance=variance+norm(P*K*P,'fro')^2/(width-1);
    end
    diagnostics(k).B_group_permuted_sd=scale*sqrt(variance);
    diagnostics(k).B_group_lift=rows(k).C_support_f1-diagnostics(k).B_group_permuted_f1;
    [rank_fit,redundant,edges]=edge_space(m);
    diagnostics(k).candidate_edges=edges;
    diagnostics(k).candidate_parameters=d*edges;
    diagnostics(k).candidate_rank=rank_fit;
    diagnostics(k).redundant_edges=redundant;
end
end

function [dimensions,redundant,edges]=edge_space(m)
r=size(m.A,2);s=size(m.B,2);
mask=reshape(any(m.C~=0,1),r,s);
sample=bsxfun(@plus,m.B(1:end-1,:),m.B(end,:));
[patterns,~,groups]=unique(double(sample~=0),'rows');
edges=nnz(mask);vital=false(r,s);dimensions=0;
for j=1:size(patterns,1)
    available=bsxfun(@and,mask,patterns(j,:)>0);
    count=sum(available,2);
    active=count>0;
    dim=rank(m.A(:,active));
    dimensions=dimensions+nnz(groups==j)*dim;
    % Multiple active channels for this direction are interchangeable
    % on these observations. Check singleton directions for dependencies.
    for h=find(count==1)'
        rest=active;rest(h)=false;
        if rank(m.A(:,rest))<dim
            vital(h,available(h,:))=true;
        end
    end
end
redundant=edges-nnz(vital);
assert(dimensions<=edges*size(m.C,1) && redundant>=0);
end
