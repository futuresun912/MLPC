function [S,H,base,delta]=mlpc_yeast_v10_infer(p,X)
%MLPC_YEAST_V10_INFER Apply a frozen smoother to queries in MULAN order.
% The additive correction only uses this query and training examples.
base=mlpc_yeast_v6_infer(p,X);
s=p.smoother;delta=zeros(size(base));
if any(s.rare)
    U=full(double(X(:,80:end)));
    U=bsxfun(@rdivide,U,max(1e-12,sqrt(sum(U.^2,2))));
    for start=1:256:size(U,1)
        rows=start:min(start+255,size(U,1));
        D=U(rows,:)*p.features.base.center{2}';
        W=exp(s.beta*bsxfun(@minus,D,max(D,[],2)));
        z=bsxfun(@rdivide,W,sum(W,2))*p.features.labels(:,s.rare);
        delta(rows,s.rare)=bsxfun(@times,bsxfun(@minus,z,s.center),s.scale);
    end
end
S=base+delta;
if nargout>1
    H=[];
    if ~isempty(p.rule),H=mlpc_decide(S,p.rule);end
end
end
