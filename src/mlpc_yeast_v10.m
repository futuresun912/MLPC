function [p,h,old]=mlpc_yeast_v10(X,Y,Q,V,seed)
%MLPC_YEAST_V10 Optional second-view smoothing of rare Yeast labels.
% The original estimator is returned in old. Both use the same 60% fit.
% Only validation rows determine the two decision rules.
if nargin<5,seed=17;end
if isempty(Q)||size(Q,1)~=size(V,1)||size(V,2)~=size(Y,2)||any(V(:)~=0 & V(:)~=1)
    error('MLPC:yeast','Expected binary validation targets aligned to queries.');
end
Y=full(double(Y));
[p,h]=mlpc_yeast_v6_fit(X,Y,seed);
rare=p.offset<.04 & p.offset>0;
m=struct('rare',rare,'gain',.16,'beta',8);
if any(rare)
    A=p.features.base.center{2};
    n=size(A,1); val=zeros(n,nnz(rare));
    for start=1:256:n
        rows=start:min(start+255,n);
        D=A(rows,:)*A';
        D(sub2ind(size(D),(1:numel(rows))',rows'))=-Inf;
        W=exp(m.beta*bsxfun(@minus,D,max(D,[],2)));
        val(rows,:)=bsxfun(@rdivide,W,sum(W,2))*Y(:,rare);
    end
    m.center=mean(val,1);
    m.scale=m.gain*std(Y(:,rare),1,1)./max(std(val,1,1),1e-10);
end
old=p;
p.smoother=m;
p.recipe='yeast10';
[h.scores,~,base]=mlpc_yeast_v10_infer(p,Q);
[old.rule,~,a]=mlpc_calibrate(Y,base,V);
[p.rule,~,b]=mlpc_calibrate(Y,h.scores,V);
h.previous=base;h.validation=b;
old.quality=quality(a);p.quality=quality(b);
end

function v=quality(m)
auc=m.auc_label;if ~isfinite(auc),auc=m.auc;end
v=(m.acc+m.auc+m.macro+m.micro+2*auc)/6;
end
