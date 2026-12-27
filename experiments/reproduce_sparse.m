function reproduce_sparse(out)
%REPRODUCE_SPARSE Run V2 without overwriting the supplied measurements.
% From repository root: setup_mlpc; reproduce_sparse('rerun/v2')
if nargin<1,out=fullfile('rerun','v2');end
root=fileparts(fileparts(mfilename('fullpath')));
if ~exist(out,'dir'),mkdir(out);end
test_sparse();
run_sparse_benchmark('',1:5,out);
run_sparse_benchmark('',1:5,fullfile(out,'extra'),'joint',fullfile(root,'protocol','extra'));
run_sparse_controls(out);
run_sparse_attribution(out);
run_sparse_convergence(out);
time_sparse(out);
run_integration_v2(out);
audit_integration_v2(out);
run_sparse_recovery(fullfile(out,'recovery.csv'),1:5);
run_sparse_recovery(fullfile(out,'recovery_stress.csv'),501:505,'figure',true);
run_sparse_recovery(fullfile(out,'order_free.csv'),501:505,'figure',true,true);
end
