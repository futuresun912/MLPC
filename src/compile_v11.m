function infer=compile_v11(p,native)
%COMPILE_V11 Cache a fitted mlpc_pipeline for repeated inference.
% infer=compile_v11(p); [scores,labels,parts]=infer(Xnew);
% Pass true to request optional sparse and Weber MEX kernels if installed.
% The fixed 64-step prediction protocol avoids cross-query stopping effects.
% Recompile after any model change. Store the original p for portability.
if nargin<2,native=false;end
validateattributes(native,{'logical'},{'scalar'});
if ~isstruct(p)||~isfield(p,'model')||~isfield(p,'rule')||isempty(p.rule)||...
        isempty(p.model.C)||isfield(p.model,'contraction')
    error('MLPC:compile','Use the original fitted pipeline.');
end
if isfield(p,'anchor')&&isfield(p,'recipeID')
    infer=@(X)mlpc_joint_v11_infer(p,X);
    return
end
p.model.nativeSparse=native && exist('mlpc_sparse_v11_mex','file')==3;
if isfield(p,'recipe')
    if ~ismember(p.recipe,{'sparse','local4','tail7','rank','yeast6'})
        error('MLPC:compile','Unsupported extended recipe.');
    end
    infer=compile_v7(p,true,native);
else
    infer=compile_personal_v9(p,native);
end
end
