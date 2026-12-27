function run_v11(out,stage)
%RUN_V11 Reproduce the final experiments with portable MATLAB or Octave.
% setup_mlpc; run_v11(fullfile('rerun','v11'),'smoke')
% setup_mlpc; run_v11()  % then python tools/audit_v11.py --raw rerun/v11
% The refit stage requires the benchmark stage. Timings are opt-in.
if nargin<1,out=fullfile('rerun','v11');end
if nargin<2,stage='all';end
stages={'smoke','benchmark','linear','refit','joint','penalty','recovery'};
if strcmp(stage,'all')
    for k=1:numel(stages),run_v11(out,stages{k});end
    return
end
names={'birds','emotions','genbase','medical','yeast','rcv1s2'};
switch stage
    case 'smoke'
        test_mlpc
        test_sparse_v11
        test_calibration_v11
        test_extensions_v10
        test_joint_v11
        test_penalty_v11
        test_recovery_v11
    case 'benchmark'
        run_v7(out,names,'v11')
        run_variants_v7(out,names(1:3),1:5,'v11')
    case 'linear'
        run_linear_v9(out,names,'v11')
    case 'refit'
        run_development_v10(out,names,1:5,'v11')
    case 'joint'
        run_joint_v11(out)
    case 'penalty'
        run_penalty_v11(out)
        stress_penalty_v11(out)
    case 'recovery'
        reproduce_recovery_v11(out)
    case 'timing'
        build_native_v11();
        time_calibration_v11(fullfile(out,'calibration_speed.csv'))
        time_sparse_v11(fullfile(out,'sparse_speed.csv'))
    otherwise
        error('MLPC:stage','Use all, timing or one of %s.',strjoin(stages,', '));
end
end
