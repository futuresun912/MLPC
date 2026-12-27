function test_recovery_v4(rows,p)
%TEST_RECOVERY_V4 Check permutation equivariance and budgets for both losses.
% No arguments runs an independent smoke seed and an API regression test.
if nargin==0
    state=rng;
    [rows,p]=run_recovery_v4('',34121,true);
    assert(isequal(state,rng));
    % Explicit V3 defaults must match the original invocation.
    options=struct('sample',[],'common',2,'discount',false,'ridge',.8);
    [r,a]=run_recovery_v3('',34121);
    [s,b]=run_recovery_v3('',34121,false,true,'figure',options);
    assert(isequaln(r,s)&&isequaln(a,b)&&isequal(state,rng));
end
n=numel(rows)/2;
assert(n>=4 && mod(n,4)==0 && numel(p)==2*n);
for i=1:n
    r=rows(i);
    assert(strcmp(r.order,'ordered')&&strcmp(rows(i+n).order,'permuted'));
    assert(r.seed==rows(i+n).seed && r.panel==rows(i+n).panel);
    assert(strcmp(r.penalty,rows(i+n).penalty));
    assert(r.increases==0 && r.iterations<=250 && isfinite(r.probe_rel_rmse));
    assert(r.A_within_zero>=.75 && r.B_within_zero>=2/3 && r.C_within_zero>=.75);
    assert(r.A_group_zero==.4*(r.panel==2) && r.B_group_zero==.2*(r.panel==2));
    assert(r.C_group_zero==0 && any(p(i).aligned.B(end,:)));
    assert(isequal(p(i).objective,p(i+n).objective));
    assert(isequal(p(i).aligned,p(i+n).aligned));
end
fprintf('PASS V4 recovery: %d paired permutations, both panels and both penalties.\n',n);
end
