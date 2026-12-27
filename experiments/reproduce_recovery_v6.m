function reproduce_recovery_v6(out)
%REPRODUCE_RECOVERY_V6 Evaluate frozen edge assignment on 35 paired draws.
% Historical V3 and V5 runs are read by summarize_recovery_v6. For each
% new seed, rebuild both references from the same generated training rows.
if nargin<1,out=fullfile('rerun','v6');end
seeds=23501:23510;
run_recovery_v3(fullfile(out,'recovery_fresh_v3.csv'),seeds);
run_recovery_v5(fullfile(out,'recovery_fresh_v5.csv'),seeds);
for cap=[50 250]
    prefix=fullfile(out,sprintf('recovery_%d_',cap));
    run_recovery_v6([prefix 'figure.csv'],[seeds 21301:21310 1:5],false,'figure',cap);
    [rows,patterns]=run_recovery_v6([prefix 'stress.csv'],501:505,true,'figure',cap);
    test_recovery_v6(rows,patterns,cap);
    run_recovery_v6([prefix 'nominal.csv'],601:605,false,'nominal',cap);
end
summarize_recovery_v6(out);
end
