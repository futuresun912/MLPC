function rows=run_projection_v7(path,seeds)
%RUN_PROJECTION_V7 Fixed-support ridge diagnostics for the V7 synthetic fit.
% setup_mlpc; run_projection_v7(fullfile('rerun','v7','projection.csv'));
% Compare stage 1 with recovery_new.csv on seeds 32901:32910. Also run on
% ten additional draws. Both panels and both original penalties are kept.
% The penalty and lambda columns refer to stage 1. Stage 2 minimizes a
% separate ridge criterion from mlpc_refine_core_v6 with the orthogonal
% residual constant omitted. Only compare objectives within each stage.
if nargin<1,path=fullfile('rerun','v7','projection.csv');end
if nargin<2,seeds=[32901:32910 34301:34310];end
rows=run_recovery_v7(path,seeds,false,'figure',50,false,@project);
end

function [models,histories]=project(fit,X,Y,o)
[p,h]=fit(X,Y,o);
[q,r]=mlpc_refine_core_v6(p,X,Y);
assert(isequal(p.A,q.A)&&isequal(p.B,q.B)&&isequal(p.C~=0,q.C~=0));
models=[p q];
histories=struct('objective',{h.objective,r.objective},'n_iter',{h.n_iter,r.n_iter});
end
