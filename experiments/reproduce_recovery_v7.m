function reproduce_recovery_v7(out)
%REPRODUCE_RECOVERY_V7 Compare V6 and V7 on 45 paired two-panel draws.
% New controls are fitted directly. Historical V6 controls are read from
% results/v6. Each order permutation contributes only one data point.
if nargin<1,out=fullfile('rerun','v7');end
seeds=32901:32910;
run_recovery_v6(fullfile(out,'recovery_new_v6.csv'),seeds);
run_recovery_v7(fullfile(out,'recovery_new.csv'),seeds);
run_recovery_v7(fullfile(out,'recovery_new_marginal.csv'),seeds,false,'figure',50,true);
old=[23501:23510 21301:21310 1:5];
run_recovery_v7(fullfile(out,'recovery_figure.csv'),old);
[rows,patterns]=run_recovery_v7(fullfile(out,'recovery_stress.csv'),501:505,true);
test_recovery_v7(rows,patterns);
run_recovery_v7(fullfile(out,'recovery_nominal.csv'),601:605,false,'nominal');
% Extend the marginal diagnostic to the historical runs using the same
% fixed scoring and fitting rules. It is never used to select a model.
run_recovery_v7(fullfile(out,'recovery_figure_marginal.csv'),old,false,'figure',50,true);
run_recovery_v7(fullfile(out,'recovery_nominal_marginal.csv'),601:605,false,'nominal',50,true);
[rows,patterns]=run_recovery_v7(fullfile(out,'recovery_stress_marginal.csv'),501:505,true,'figure',50,true);
test_recovery_v7(rows,patterns);
summarize_recovery_v7(out);
end
