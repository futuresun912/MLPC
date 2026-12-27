function reproduce(outdir)
%REPRODUCE Run the real-data tests, ablations and synthetic diagnostics.
% Run from the repository root after building the six datasets.
% Write into a separate folder so the supplied reference results stay intact.
setup_mlpc();
if nargin<1, outdir='rerun'; end
if ~exist(outdir,'dir'), mkdir(outdir); end
test_mlpc();
run_experiments('',fullfile(outdir,'main'));
run_ablations(outdir);
run_diagnostics(outdir);
run_sensitivity(outdir);
run_synthetic(fullfile(outdir,'synthetic.csv'),1:5);
run_continuation(fullfile(outdir,'continuation.csv'),1:5);
end
