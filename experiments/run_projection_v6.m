function rows=run_projection_v6(path,seeds)
%RUN_PROJECTION_V6 Paired synthetic diagnostics, both stages fixed in advance.
% Report the input TT and post-fit ridge estimate on every draw. Stage 1
% tracks ESTF and stage 2 the separate compressed ridge objective, with
% the constant orthogonal residual omitted. Their scales differ.
if nargin<1,path=fullfile('rerun','v6','projection.csv');end
if nargin<2,seeds=[24501:24510 23501:23510 1:5];end
rows=run_recovery_v6(path,seeds,false,'figure',50,@project);
end

function [models,histories]=project(fit,X,Y,o)
[p,h]=fit(X,Y,o);
[q,r]=mlpc_refine_core_v6(p,X,Y);
assert(isequal(p.A,q.A)&&isequal(p.B,q.B)&&isequal(p.C~=0,q.C~=0));
models=[p q];
histories=struct('objective',{h.objective,r.objective},'n_iter',{h.n_iter,r.n_iter});
end
