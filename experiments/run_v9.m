function run_v9(out,stage)
%RUN_V9 Recreate V9 records, optionally select a single experiment.
% setup_mlpc; run_v9(fullfile('rerun','v9'),'smoke')
% setup_mlpc; run_v9(); then python tools/audit_v9.py --raw rerun/v9
% Use a fresh output directory after changing code, data or options.
% Timings are optional. See time_personal_v9 and time_packed_v9.
if nargin<1,out=fullfile('rerun','v9');end
if nargin<2,stage='all';end
stages={'smoke','benchmark','linear','personal','yeast','recovery'};
if strcmp(stage,'all')
    for i=1:numel(stages),run_v9(out,stages{i});end
    return
end
names={'birds','emotions','genbase','medical','yeast','rcv1s2'};
switch stage
    case 'smoke'
        test_linear_v9
        test_personal_v9
        test_recovery_v9
    case 'benchmark'
        run_v7(out,names,'v9')
        run_variants_v7(out,names(1:3),1:5,'v9')
    case 'linear'
        run_linear_v9(out)
    case 'personal'
        folder=fullfile(out,'personal');
        cache_personal_v9(folder)
        score_personal_v9(folder)
    case 'yeast'
        run_yeast_refit_v9(fullfile(out,'yeast'))
    case 'recovery'
        reproduce_recovery_v9(out)
    otherwise
        error('MLPC:stage','Use all, smoke, benchmark, linear, personal, yeast or recovery.');
end
end
