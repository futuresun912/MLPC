function infer=compile_personal_v9(p,fastWeber)
%COMPILE_PERSONAL_V9 Freeze a linear pipeline for repeated prediction.
% infer=compile_personal_v9(p,true); [S,H,parts]=infer(Xnew);
% Build after all parameter changes. Use the fixed 64-update solver with
% optional native tiles, plus packed sparse C blocks when within 64 MiB.
% The input remains usable for training diagnostics or recalibration.
if nargin<2,fastWeber=false;end
if ~islogical(fastWeber)||~isscalar(fastWeber)||isfield(p,'recipe')||...
        ~isfield(p,'width')||~isfield(p,'model')||~isfield(p,'rule')||...
        ~isfield(p,'features')||isempty(p.model.C)
    error('MLPC:compile','Expected a fitted linear pipeline and a logical flag.');
end
p.recipe='sparse';
p.model.fastWeber=fastWeber;
p=mlpc_snapshot(p,true);
infer=@(X)mlpc_infer(p,X);
end
