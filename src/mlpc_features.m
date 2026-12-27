function [Z,NX,state]=mlpc_features(X,state)
% Fit preprocessing when state lacks a scale. Apply it otherwise.
if ~ismatrix(X)||~isreal(X)||any(~isfinite(nonzeros(X)))
    error('MLPC:features','Expected finite real feature values.');
end
X=double(X); fit=~isfield(state,'scale');
if fit
    state.keep=find(any(X,1));
    if isfield(state,'selected'), state.keep=state.selected; end
end
if state.text
    NX=X;
    if state.transform==2, NX=spfun(@sqrt,X); end
    len=sqrt(full(sum(NX.^2,2)));
    NX=spdiags(1./max(1e-12,len),0,size(NX,1),size(NX,1))*NX;
    if fit, state.scale=1; end
    Z=NX(:,state.keep);
else
    Z=full(X(:,state.keep));
    if fit
        state.mean=mean(Z,1);
        state.scale=std(Z,0,1); state.scale(state.scale<1e-10)=1;
    end
    Z=bsxfun(@rdivide,bsxfun(@minus,Z,state.mean),state.scale);
    Z=max(-6,min(6,Z));
    NX=Z;
    if state.transform==2
        % Nonlinear comparison feature map. Centers use the fit rows only.
        if fit
            count=min(384,size(Z,1)); state.centers=Z(1:count,:);
            P=state.centers;
            D=bsxfun(@plus,sum(P.^2,2),sum(P.^2,2)')-2*(P*P');
            state.width=max(median(D(:)),1e-6);
            state.chol=chol(exp(-max(0,D)/state.width)+.01*eye(count));
        end
        P=state.centers;
        D=bsxfun(@plus,sum(Z.^2,2),sum(P.^2,2)')-2*(Z*P');
        Z=exp(-max(D,0)/state.width)/state.chol;
    end
end
if state.bias~=0, Z=[Z,state.bias*ones(size(Z,1),1)]; end
end
