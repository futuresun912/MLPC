function reproduce_recovery_v4(out)
%REPRODUCE_RECOVERY_V4 Refit synthetic comparisons for two Fig. 3 panels.
%   setup_mlpc; reproduce_recovery_v4('rerun/v4')
% V3 reference CSVs for seeds 1:5, 501:505 and 601:605 are shipped with
% the project. Use reproduce_recovery_v3 to regenerate them separately.
% V4 pilot seeds 7101:7110 are excluded from every comparison.
if nargin<1,out=fullfile('rerun','v4');end
run_recovery_v4(fullfile(out,'recovery.csv'),1:5);
[rows,p]=run_recovery_v4(fullfile(out,'recovery_stress.csv'),501:505,true);
test_recovery_v4(rows,p);
run_recovery_v4(fullfile(out,'recovery_nominal.csv'),601:605,false,'nominal');
run_recovery_v3(fullfile(out,'recovery_v3_fresh.csv'),9101:9110);
run_recovery_v4(fullfile(out,'recovery_fresh.csv'),9101:9110);
summarize_recovery_v4(out);
audit_recovery_v4(out);
end
