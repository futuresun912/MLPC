function rows=run_projection_v8(path,seeds)
%RUN_PROJECTION_V8 Fixed-support ridge diagnostics for the V8 synthetic fit.
% setup_mlpc; run_projection_v8(fullfile('rerun','v8','projection.csv'));
% Compare stage 1 with recovery_new.csv on seeds 38401:38415. Also run on
% fifteen additional draws. Both panels and both original penalties are kept.
% The penalty and lambda columns refer to stage 1. Stage 2 minimizes a
% separate ridge criterion from mlpc_refine_core_v6 with the orthogonal
% residual constant omitted. Only compare objectives within each stage.
if nargin<1,path=fullfile('rerun','v8','projection.csv');end
if nargin<2,seeds=[38401:38415 40101:40115];end
rows=run_recovery_v8(path,seeds,false,'figure',50,true,@project);
end

function [models,histories]=project(fit,X,Y,o)
[p,h]=fit(X,Y,o);
[q,r]=mlpc_refine_core_v6(p,X,Y);
assert(isequal(p.A,q.A)&&isequal(p.B,q.B)&&isequal(p.C~=0,q.C~=0));
models=[p q];
histories=struct('objective',{h.objective,r.objective},'n_iter',{h.n_iter,r.n_iter});
end
