function p=mlpc_tail_v7_setup(p,X,Y)
%MLPC_TAIL_V7_SETUP Prepare a frequency-dependent text readout on a V6 TT.
% No term identities, validation labels or other splits enter the weights.
assert(issparse(X) && size(X,1)==p.model.n && isequal(p.count,full(sum(Y,1))));
p=mlpc_cold_v7_fit(p,X,Y);
B=sparse(X~=0);df=full(sum(B,1))';
[i,j,w]=find(B'*full(double(Y)));freq=p.count(:);freq=freq(j);
lift=max(0,log((.1+w)./(.1+df(i).*freq/p.model.n)));
% Common labels emphasize repeated, high-lift associations.
v=w.*lift.^2./((df(i)+.1).^.15.*(1+freq).^.85);
% For one or two positives, discount words already explained by any
% class. Use the less aggressive single-log correction for these labels.
salience=full(max(p.excess,[],2));
few=freq<=2;
v(few)=w(few).*lift(few)./((df(i(few))+.1).^.3.*(1+freq(few)).^.7) ...
    ./(10*(.01+salience(i(few)))).^.25;
p.readout=sparse(i,j,v,size(B,2),numel(p.count));
p.recipe='tail7';
end
