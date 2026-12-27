function diagnostics=diagnose_recovery_v8(rows,patterns)
%DIAGNOSE_RECOVERY_V8 Inspect C after fitting and endpoint-only alignment.
% Restrict both TP and denominators to exposed entries only for the
% secondary C_exposed_f1. A C edge touches the effective coefficient map
% if A(:,i) and B(1:n,j)+B(end,j) are both nonzero. Exposure is necessary
% but insufficient for identifiability. C_support_f1 keeps all entries.
%
% B_permuted_f1 is expected F1 when permuting fitted C slices on the B
% axis, with both endpoints and their alignment held fixed. The grouped
% version exchanges only columns sharing an estimated B activity pattern.
% This is an analytic reference for localization within a group, not
% a hypothesis test or an alternative permutation alignment.
assert(numel(rows)==numel(patterns));
diagnostics=struct([]);
for i=1:numel(rows)
    t=patterns(i).truth;m=patterns(i).aligned;
    r=size(t.A,2);s=size(t.B,2);
    U=t.C~=0;V=m.C~=0;
    activeA=any(t.A,1);
    activeB=any(bsxfun(@plus,t.B(1:end-1,:),t.B(end,:)),1);
    exposed=logical(kron(activeB,activeA));
    up=U(:,exposed);vp=V(:,exposed);
    assert(nnz(up)>0 && nnz(V)>0);
    rec=struct('seed',rows(i).seed,'panel',rows(i).panel,...
        'penalty',rows(i).penalty,'C_support_f1',rows(i).C_support_f1,...
        'C_exposed_f1',2*nnz(up&vp)/(nnz(up)+nnz(vp)),...
        'truth_exposed',nnz(up)/nnz(U),'fit_exposed',nnz(vp)/nnz(V));
    % K(a,b) counts exact support intersections for one channel pair.
    d=size(t.C,1);
    K=double(reshape(U,d*r,s))'*double(reshape(V,d*r,s));
    scale=2/(nnz(U)+nnz(V));
    assert(abs(scale*trace(K)-rec.C_support_f1)<1e-10);
    [~,~,group]=unique(double(m.B~=0)','rows');
    equal=bsxfun(@eq,group,group');
    prob=bsxfun(@rdivide,equal,sum(equal,2));
    rec.B_permuted_f1=scale*sum(K(:))/s;
    rec.B_group_permuted_f1=scale*sum(K(:).*prob(:));
    diagnostics(i)=rec; %#ok<AGROW>
end
end
