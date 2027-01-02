function run_tests()
%RUN_TESTS Run both offline suites, restoring the caller's path and RNG.
oldPath=path;state=rng;
restorePath=onCleanup(@()path(oldPath)); %#ok<NASGU>
restoreRng=onCleanup(@()rng(state)); %#ok<NASGU>
setup_mlpc();
test_icdm();
test_kais();
disp('MLPC and MVMLPC checks passed.');
end
