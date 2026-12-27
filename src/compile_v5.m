function infer=compile_v5(p,fixedWeber)
%COMPILE_V5 Cache Weber geometry and pack large sparse tensor contractions.
% Compile again after editing the model. The snapshot owns its cache.
% Pass true for streaming to use exactly 64 Weber updates per query,
% independent of the stopping time of other rows in a batch.
if nargin<2,fixedWeber=false;end
p=mlpc_snapshot(p,fixedWeber);
infer=@(X)predict_v5(p,X);
end
