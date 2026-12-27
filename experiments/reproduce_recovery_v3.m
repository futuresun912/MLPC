function reproduce_recovery_v3(out)
%REPRODUCE_RECOVERY_V3 Rebuild V3 synthetic comparisons and check stability.
% From the project root: setup_mlpc; reproduce_recovery_v3('rerun/v3')
% Reference runs with an identical solver and V2's edge estimator are
% regenerated where absent in results/v2. The fixed ordered reference is
% results/v2/recovery.csv and the shuffled one is results/v2/order_free.csv.
if nargin<1,out=fullfile('rerun','v3');end
if ~exist(out,'dir'),mkdir(out);end
test_recovery_v3();
run_recovery_v3(fullfile(out,'recovery.csv'),1:5);
run_recovery_v3(fullfile(out,'recovery_ordered.csv'),1:5,false,false);
[rows,p]=run_recovery_v3(fullfile(out,'recovery_stress.csv'),501:505,true);
n=numel(rows)/2;
for i=1:n
    assert(strcmp(rows(i).order,'ordered') && strcmp(rows(i+n).order,'permuted'));
    for k={'A','B','C'}
        assert(isequal(p(i).aligned.(k{1}),p(i+n).aligned.(k{1})));
    end
end
run_sparse_recovery(fullfile(out,'recovery_v2_free.csv'),1:5,'figure',false,true);
% Perturbed simulator. Nominal has irregular A support and one extra
% edge per feature, violating the shared-mask assumption of both solvers.
run_recovery_v3(fullfile(out,'recovery_nominal.csv'),601:605,false,true,'nominal');
run_sparse_recovery(fullfile(out,'recovery_v2_nominal.csv'),601:605,'nominal',false,true);
end
