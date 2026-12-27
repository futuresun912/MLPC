function [S,H,parts]=mlpc_joint_v10_infer(p,X)
%MLPC_JOINT_V10_INFER Predict on features only using a fixed joint pipeline.
% parts exposes scores before cold-label replacement, and the pooled code
% intervention. The latter holds the joint decision rule fixed.
[Z,N]=mlpc_joint_v10_map(X,p.features);
if nargout>2
    [S,parts,pool]=mlpc_predict(p.model,Z,N);
    parts.raw=S;parts.pool=pool;
else
    S=mlpc_predict(p.model,Z,N);
end
S=mlpc_joint_v10_offset(p,X,S);
if nargout>1,H=mlpc_decide(S,p.rule);end
end
