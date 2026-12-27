function [gain,S,loss]=mlpc_gain_v9(U,L,pool,V)
%MLPC_GAIN_V9 Bounded one-dimensional ridge fit on validation scores.
% U global, L uncalibrated local, pool the training-mean local score.
% pool MUST be zero for isolated rows. The regularization scale makes
% the fitted gain invariant to replication of the validation rows.
V=full(double(V));
if ~isequal(size(U),size(L),size(pool),size(V))||isempty(V)||...
    ~isreal(U)||~isreal(L)||~isreal(pool)||any(~isfinite(U(:)))||...
    any(~isfinite(L(:)))||any(~isfinite(pool(:)))||any(V(:)~=0 & V(:)~=1)
    error('MLPC:gain','Expected aligned real scores and binary validation targets.');
end
D=L-pool;R=V-U-pool;
energy=sum(D(:).^2);
gain=1;
if energy>eps*max(1,sum(R(:).^2))
    gain=min(1.5,max(0,(sum(D(:).*R(:))/energy+.1)/1.1));
end
if gain==1
    S=U+L;
else
    S=U+(pool+gain*D);
end
loss=[mean((V(:)-(U(:)+L(:))).^2),mean((V(:)-S(:)).^2)];
end
