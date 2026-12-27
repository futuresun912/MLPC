function infer=compile_v7(p,fixedWeber,fastWeber)
%COMPILE_V7 Freeze a model for repeated queries. Rebuild after any edit.
% Optional fixedWeber uses exactly 64 updates, independent of the batch.
% Optional fastWeber requests the separate native implementation.
if nargin<2,fixedWeber=false;end
if nargin<3,fastWeber=isfield(p.model,'fastWeber') && isequal(p.model.fastWeber,true);end
assert(islogical(fastWeber)&&isscalar(fastWeber));
p.model.fastWeber=fastWeber;
if ~strcmp(p.recipe,'tail7')
    infer=compile_v6(p,fixedWeber);
    return
end
p=mlpc_snapshot(p,fixedWeber);
p.model.contraction.transposed=p.model.C';
p.model.C=[];
infer=@(X)predict_v7(p,X);
end
