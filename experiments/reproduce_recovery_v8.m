function reproduce_recovery_v8(out)
%REPRODUCE_RECOVERY_V8 Benchmark the V8 allocator and matched controls.
% Historical V7 records are supplied with the repository. Each seed has
% two panels and two penalizations. Reordered stress fits count once.
if nargin<1,out=fullfile('rerun','v8');end
fresh=38401:38415;
previous=[23501:23510 21301:21310 1:5 32901:32910];
[r,p]=run_recovery_v8(fullfile(out,'recovery_new.csv'),fresh);
diagnostics=diagnose_recovery_v8(r,p);
run_recovery_v7(fullfile(out,'recovery_new_v7.csv'),fresh);
[r,p]=run_recovery_v8(fullfile(out,'recovery_figure.csv'),previous);
diagnostics=[diagnostics diagnose_recovery_v8(r,p)];
[r,p]=run_recovery_v8(fullfile(out,'recovery_nominal.csv'),601:605,false,'nominal');
diagnostics=[diagnostics diagnose_recovery_v8(r,p)];
[r,p]=run_recovery_v8(fullfile(out,'recovery_stress.csv'),501:505,true);
test_recovery_v7(r,p);
ids=strcmp({r.order},'ordered');
diagnostics=[diagnostics diagnose_recovery_v8(r(ids),p(ids))];
run_recovery_v8(fullfile(out,'recovery_plain.csv'),fresh,false,'figure',50,false);
summarize_recovery_v8(out,diagnostics);
end
