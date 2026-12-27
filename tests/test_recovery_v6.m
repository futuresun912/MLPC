function test_recovery_v6(rows,patterns,cap)
%TEST_RECOVERY_V6 Verify paired permutations, budgets and early stopping.
if nargin==0
    state=rng;cap=50;
    [rows,patterns]=run_recovery_v6('',28373,true);
    [fullRows,fullPatterns]=run_recovery_v6('',28373,false,'figure',250);
    assert(isequal(state,rng)&&numel(rows)==2*numel(fullRows));
    for i=1:numel(fullRows)
        a=patterns(i).objective;b=fullPatterns(i).objective;
        assert(isequal(a,b(1:numel(a))));
        assert(rows(i).iterations==min(cap,fullRows(i).iterations));
    end
end
n=numel(rows)/2;
assert(n>=4 && mod(n,4)==0 && numel(patterns)==2*n);
for i=1:n
    r=rows(i);p=rows(i+n);
    assert(strcmp(r.order,'ordered')&&strcmp(p.order,'permuted'));
    assert(r.seed==p.seed && r.panel==p.panel && strcmp(r.penalty,p.penalty));
    assert(isfinite(r.probe_rel_rmse) && r.increases==0 && r.iterations<=cap);
    assert(r.A_within_zero>=.75 && r.B_within_zero>=2/3 && r.C_within_zero>=.75);
    assert(r.A_group_zero==.4*(r.panel==2) && r.B_group_zero==.2*(r.panel==2));
    assert(r.C_group_zero==0 && any(patterns(i).aligned.B(end,:)));
    assert(isequal(patterns(i).aligned,patterns(i+n).aligned));
    assert(isequal(patterns(i).objective,patterns(i+n).objective));
    C=patterns(i).aligned.C~=0;
    assert(all(all(bsxfun(@eq,C,C(1,:))))&&nnz(C(1,:))<=33);
end
fprintf('PASS V6 support, %d paired permutations and %d-sweep cap.\n',n,cap);
end
