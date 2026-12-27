function [S,H,parts,base]=mlpc_yeast_v6_infer(p,X)
%MLPC_YEAST_V6_INFER Combine the shared kernel evidence and one sparse TT.
% The optional final output is the unmodified V5 score for paired checks.
% parts.offset includes the complete nonlinear change to the TT scores.
[Z,N]=mlpc_yeast_v5_map(X,p.features);
[~,parts]=mlpc_predict(p.model,[Z*p.scale,.2*ones(size(Z,1),1)],N,5);
parts.rawBquery=parts.Bquery;
parts.Bquery=parts.rawBquery*p.gain;
parts.local=parts.local*p.gain;
tt=parts.globalScores+parts.local;
base=tt+p.offset;
l=numel(p.offset);
% Invert the ninth channel's fixed scaling. Reuse exactly the training
% moments of the pool that produces the quadratic features of the TT.
M=.8*mean(reshape(Z(:,1:8*l),size(Z,1),l,8),3)+.2*Z(:,8*l+(1:l))/sqrt(2);
pool=(M-p.features.pool.mu)./p.features.pool.sd;
pooled=p.link.poolGain*(pool.*p.link.sigma);
[S,parts.preLink]=mlpc_yeast_v6_link(p,tt,pooled);
parts.pooled=pooled;
parts.offset=S-tt;
if nargout>1
    H=[];
    if ~isempty(p.rule),H=mlpc_decide(S,p.rule);end
end
end
