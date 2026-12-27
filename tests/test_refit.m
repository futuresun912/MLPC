function test_refit()
%TEST_REFIT Optional end-to-end regression test against a run on this host.
% Use within the same numerical environment as run_experiments.
root=fileparts(fileparts(mfilename('fullpath')));
for name={'birds','emotions','genbase','medical','rcv1s2','yeast'}
    n=name{1}; [p,~,z]=refit_split(n,1);
    a=load(fullfile(root,'results','main','predictions',[n '_1_linear.mat']));
    d=load(fullfile(root,'data',[n '.mat']));
    [S,H]=mlpc_infer(p,d.X(a.test,:));
    err=max(abs(S(:)-a.S(:)));
    assert(err<1e-9 && isequal(H,a.H));
    fprintf('%s max score difference %.4g, ACC %.5f\n',n,err,z.acc);
    clear p a d
end
end
