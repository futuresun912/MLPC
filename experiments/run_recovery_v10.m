function [rows,patterns]=run_recovery_v10(csvfile,seeds,layout,sweeps)
%RUN_RECOVERY_V10 Three paired stages for each penalty and each panel.
%   setup_mlpc; run_recovery_v10('rerun/v10/recovery_fresh.csv')
% Stage 1 is exactly V9. Stage 2 fits isotropic prediction ridge. Stage 3
% regularizes deviations from the mean map. Both refits start at stage 1.
% Objective values are comparable only within a stage. Original penalty
% and lambda fields describe the V9 fit throughout. For stages 2 and 3
% see mlpc_recovery_v10 for the lambda formula and stabilizer.
if nargin<1,csvfile='';end
if nargin<2,seeds=53401:53415;end
if nargin<3,layout='figure';end
if nargin<4,sweeps=50;end
[rows,patterns]=run_recovery_v9(csvfile,seeds,false,layout,sweeps,.25,@refit);
end

function [models,traces]=refit(fit,X,Y,o)
[p,h]=fit(X,Y,o);
[a,u]=mlpc_recovery_v10(p,X,Y,0,.25);
[b,v]=mlpc_recovery_v10(p,X,Y,10,.25);
assert(isequal(a.A,b.A,p.A)&&isequal(a.B,b.B,p.B));
assert(isequal(a.C~=0,b.C~=0,p.C~=0));
models=[p a b];
traces=struct('objective',{h.objective,u.objective,v.objective},...
    'n_iter',{h.n_iter,u.n_iter,v.n_iter});
end
