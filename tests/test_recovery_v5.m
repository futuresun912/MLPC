function test_recovery_v5(rows,patterns)
%TEST_RECOVERY_V5 Check shared-budget fits under label/sample permutations.
if nargin==0
    state=rng;
    [rows,patterns]=run_recovery_v5('',35421,true);
    assert(isequal(state,rng));
    [r,p]=run_recovery_v4('',35421);
    [s,q]=run_recovery_v4('',35421,false,'figure',false,[]);
    assert(isequaln(r,s) && isequaln(p,q) && isequal(state,rng));
    assert(all([rows(1:numel(r)).A_support_f1]==[r.A_support_f1]));
end
n=numel(rows)/2;
assert(n>=4 && mod(n,4)==0 && numel(patterns)==2*n);
for i=1:n
    r=rows(i); b=rows(i+n);
    assert(strcmp(r.order,'ordered') && strcmp(b.order,'permuted'));
    assert(r.panel==b.panel && r.seed==b.seed && strcmp(r.penalty,b.penalty));
    assert(r.increases==0 && r.iterations<=250 && isfinite(r.probe_rel_rmse));
    assert(r.A_within_zero>=.75 && r.B_within_zero>=2/3 && r.C_within_zero>=.75);
    assert(r.A_group_zero==.4*(r.panel==2) && r.B_group_zero==.2*(r.panel==2));
    assert(r.C_group_zero==0 && any(patterns(i).aligned.B(end,:)));
    assert(isequal(patterns(i).aligned,patterns(i+n).aligned));
    assert(isequal(patterns(i).objective,patterns(i+n).objective));
    C=patterns(i).aligned.C~=0;
    assert(all(all(bsxfun(@eq,C,C(1,:)))) && nnz(C(1,:))<=33);
end
fprintf('PASS V5 recovery, %d paired permutations on two panels and two penalties.\n',n);
end
