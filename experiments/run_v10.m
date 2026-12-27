function run_v10(out,stage)
%RUN_V10 Generate all V10 evidence or one named stage.
% Run setup_mlpc first. The development stage requires benchmark records.
% Use a fresh directory after changing any data, code or settings.
% Optional CPU microbenchmark: time_multiview_v10(fullfile(out,'multiview_speed.csv'))
if nargin<1,out=fullfile('rerun','v10');end
if nargin<2,stage='all';end
stages={'smoke','benchmark','linear','development','yeast','multiview','joint','penalty','recovery'};
if strcmp(stage,'all')
    for j=1:numel(stages),run_v10(out,stages{j});end
    return
end
names={'birds','emotions','genbase','medical','yeast','rcv1s2'};
switch stage
    case 'smoke'
        test_extensions_v10
        test_multiview_v10
        test_joint_v10
        test_penalty_v10
        test_recovery_v10
    case 'benchmark'
        run_v7(out,names,'v10')
        run_variants_v7(out,names(1:3),1:5,'v10')
    case 'linear'
        run_linear_v9(out,names,'v10')
    case 'development'
        run_development_v10(out)
    case 'yeast'
        run_yeast_v10(out)
    case 'multiview'
        run_multiview_v10(out)
    case 'joint'
        run_joint_v10(out)
        run_joint_v10(out,'genbase','grouped')
    case 'penalty'
        run_penalty_v10(out)
        support_penalty_v10(out)
    case 'recovery'
        reproduce_recovery_v10(out)
    otherwise
        error('MLPC:stage','Use all or one of %s.',strjoin(stages,', '));
end
end
