function test_recovery_v3()
%TEST_RECOVERY_V3 Verify mask constraints, RNG isolation and equivariance.
% Uses a seed separate from pilot and reported data. Test the entire
% simulated estimation pipeline including independent latent alignment.
state=rng;
[r,p]=run_recovery_v3('',31415,true);
assert(isequal(state,rng));
assert(numel(r)==8 && numel(p)==8);
for i=1:4
    assert(strcmp(r(i).order,'ordered')&&strcmp(r(i+4).order,'permuted'));
    assert(r(i).increases==0 && r(i).iterations<=250);
    assert(isfinite(r(i).train_rel_rmse) && isfinite(r(i).probe_rel_rmse));
    assert(r(i).A_within_zero>=.75 && r(i).B_within_zero>=2/3 && r(i).C_within_zero>=.75);
    assert(abs(r(i).A_group_zero-.4*(r(i).panel==2))<1e-12);
    assert(abs(r(i).B_group_zero-.2*(r(i).panel==2))<1e-12);
    assert(r(i).C_group_zero==0);
    assert(isequal(p(i).objective,p(i+4).objective));
    for key={'A','B','C'}
        field=key{1};
        assert(isequal(p(i).aligned.(field),p(i+4).aligned.(field)));
        rate=r(i).([field '_support_f1']);
        assert(isfinite(rate)&&rate>=0&&rate<=1);
    end
end
fprintf('PASS simulated V3 recovery: budgets, monotonicity, permutation and RNG.\n');
end
