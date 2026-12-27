function reproduce_recovery_v5(out)
%REPRODUCE_RECOVERY_V5 Paired Fig. 3 reconstruction, no test-time selection.
%   setup_mlpc; reproduce_recovery_v5('rerun/v5')
% Regenerate the two control fits and V5 on shared seeds with the original
% objective, initialization seed, iteration cap and support scoring.
% Reuse archived V3/V4 stress and nominal runs in summarize_recovery_v5.
if nargin<1,out=fullfile('rerun','v5');end
seeds=[21301:21310 1:5];
run_recovery_v3(fullfile(out,'main3.csv'),seeds);
run_recovery_v4(fullfile(out,'main4.csv'),seeds);
run_recovery_v5(fullfile(out,'main5.csv'),seeds);
[r,p]=run_recovery_v5(fullfile(out,'stress5.csv'),501:505,true);
test_recovery_v5(r,p);
run_recovery_v5(fullfile(out,'nominal5.csv'),601:605,false,'nominal');
summarize_recovery_v5(out);
end
