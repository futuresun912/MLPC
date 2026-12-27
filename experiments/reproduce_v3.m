function reproduce_v3(out)
%REPRODUCE_V3 Rebuild the three V3 blocks and independent diagnostics.
% Run from project root. The previous Rcv1s2 rows are reused in the first
% two blocks. fit_v3('rcv1s2',split,block) refits them from the raw data.
if nargin<1,out=fullfile('rerun','v3');end
test_mlpc();test_sparse();test_speed();test_rank_v3();test_residual();test_terms_v3();
for block={'main','extra','fresh'}
    run_joint_v3(out,block{1});
end
run_fresh_rcv(out);
run_rank_v3(out);
run_rank_v3(out,{'genbase','medical','yeast'},{'joint'},{'fresh'});
run_terms_v3(out);
run_alignment_v3(out);
reproduce_recovery_v3(out);
time_v3(out);
end
