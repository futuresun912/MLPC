function [S,H,detail]=mvmlpc_apply(m,Q)
% Apply the fitted transforms and selected code transfer.
% Frozen predictors use mvmlpc_infer. Only full or packed models expose
% the separate global, individual and code diagnostics.
if isfield(m,'kind') && strcmp(m.kind,'compiled')
    if nargout>2
        error('MV:compiled','Diagnostics require a fitted or packed model.');
    elseif nargout>1
        [S,H]=mvmlpc_infer(m,Q);
    else
        S=mvmlpc_infer(m,Q);
    end
    return
end
Z=mv_transform(Q,m.maps);
if nargout>2
    [G,L,b]=mv_scores(m,Z);
    S=G+m.gain*L;detail=struct('global',G,'local',L,'coefficients',b);
else
    B=m.F{end};
    if strcmp(m.opt.part,'global')
        u=repmat(B(end,:),size(Z{1},1),1);
    else
        u=mv_codes(m,Z);
        u=B(end,:)+m.gain*u;
    end
    S=mv_forward(Z,m.F,m.shape,u);
end
if nargout>=2,H=mv_decide(S,m.rule);end
end
