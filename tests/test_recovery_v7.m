function test_recovery_v7(rows,patterns)
%TEST_RECOVERY_V7 Check order, constrained supports and nested iteration paths.
if nargin==0
    state=rng;
    [rows,patterns]=run_recovery_v7('',33663,true);
    base=run_recovery_v6('',33663);
    check=run_recovery_v7('',33663,false,'figure',50,true);
    [small,p]=run_recovery_v7('',33663,false,'figure',5);
    assert(isequal(state,rng));
    for j=1:4
        assert(isequal(p(j).objective,patterns(j).objective(1:numel(p(j).objective))));
        assert(small(j).iterations==min(5,rows(j).iterations));
        % Both model variants use identical data and endpoint budgets.
        assert(base(j).seed==rows(j).seed && check(j).seed==rows(j).seed);
        assert(check(j).A_group_zero==base(j).A_group_zero);
        assert(check(j).B_group_zero==base(j).B_group_zero);
    end
    assert(any([rows(1:4).objective_start]~=[check.objective_start]));
end
n=numel(rows)/2;
assert(n>=4 && mod(n,4)==0 && numel(patterns)==2*n);
for i=1:n
    r=rows(i);q=rows(i+n);
    assert(strcmp(r.order,'ordered') && strcmp(q.order,'permuted'));
    assert(r.seed==q.seed && r.panel==q.panel && strcmp(r.penalty,q.penalty));
    assert(isequal(patterns(i).aligned,patterns(i+n).aligned));
    assert(isequal(patterns(i).objective,patterns(i+n).objective));
    assert(r.increases==0 && r.iterations<=50 && isfinite(r.probe_rel_rmse));
    assert(r.A_within_zero>=.75 && r.B_within_zero>=2/3 && r.C_within_zero>=.75);
    assert(r.A_group_zero==.4*(r.panel==2) && r.B_group_zero==.2*(r.panel==2));
    assert(r.C_group_zero==0 && any(patterns(i).aligned.B(end,:)));
    % The proximal map can remove individual entries from the shared mask.
    assert(nnz(any(patterns(i).aligned.C,1))<=33);
end
fprintf('PASS V7 synthetic checks for %d permutation pairs.\n',n);
end
