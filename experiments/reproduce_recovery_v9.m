function reproduce_recovery_v9(out)
%REPRODUCE_RECOVERY_V9 Run paired Fig. 3 simulations and support audits.
% 60 previous seeds and 15 new draws, two panels and matched penalties.
% V8 historical paired scores come from the archived per-draw records.
% Neither pilot 41501:41520 nor the smoke test seed enters these results.
if nargin<1,out=fullfile('rerun','v9');end
fresh=45501:45515;
historical=[1:5 21301:21310 23501:23510 32901:32910 38401:38415];
[r,p]=run_recovery_v8(fullfile(out,'recovery_new_v8.csv'),fresh);
control=diagnose_recovery_v9(r,p);
[r,p]=run_recovery_v9(fullfile(out,'recovery_new.csv'),fresh);
diagnostics=diagnose_recovery_v9(r,p);
[r,p]=run_recovery_v9(fullfile(out,'recovery_nominal.csv'),601:605,false,'nominal');
diagnostics=[diagnostics diagnose_recovery_v9(r,p)];
[r,p]=run_recovery_v9(fullfile(out,'recovery_stress.csv'),501:505,true);
test_recovery_v7(r,p);
ids=strcmp({r.order},'ordered');
diagnostics=[diagnostics diagnose_recovery_v9(r(ids),p(ids))];
[r,p]=run_recovery_v9(fullfile(out,'recovery_figure.csv'),historical);
diagnostics=[diagnostics diagnose_recovery_v9(r,p)];
summarize_recovery_v9(out,diagnostics,control);
end
