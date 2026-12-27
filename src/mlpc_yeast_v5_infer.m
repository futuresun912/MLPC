function [S,H,parts]=mlpc_yeast_v5_infer(p,X)
%MLPC_YEAST_V5_INFER Apply frozen kernel maps, TT and local shrinkage.
[Z,N]=mlpc_yeast_v5_map(X,p.features);
[~,parts]=mlpc_predict(p.model,[Z*p.scale,.2*ones(size(Z,1),1)],N,5);
% Expose both the Weber estimate and effective coefficient used in scores.
parts.rawBquery=parts.Bquery;
parts.Bquery=parts.rawBquery*p.gain;
parts.local=parts.local*p.gain;
parts.offset=repmat(p.offset,size(X,1),1);
S=parts.globalScores+parts.local+parts.offset;
if nargout>1
    H=[];
    if ~isempty(p.rule),H=mlpc_decide(S,p.rule);end
end
end
