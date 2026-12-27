function [q,info,base,weighted]=mlpc_recovery_v11(m,X,Y)
%MLPC_RECOVERY_V11 One robust C update and a sparse prediction readout.
% For a tiny V9 synthetic fit m, use the same observed X,Y in fit order.
% q is the final model. base is the V10 fit. weighted is the intermediate
% robust fit before local attenuation. No true maps or support are inputs.
% info.fit.objective and info.robust.objective belong to those respective
% C solves. This procedure is a simulation extension of the paper objective.
[base,h]=mlpc_recovery_v10(m,X,Y,10,.25);
n=size(X,1);r=size(m.A,2);s=size(m.B,2);
D=repmat(m.B(end,:),n,1);
common=mlpc_contract(X*base.C,D,r)*base.A';
residual=sqrt(sum((Y-common).^2,2))./max(eps,sqrt(sum(X.^2,2)));
% A single reweighting step reduces the influence of large deviations
% from the fitted global map. Cap both leverage and downweighting.
w=max(.2,min(5,max(eps,median(residual))./max(eps,residual)));
% Preserve the unweighted lambda despite V10 normalizing by mean dual
% diagonal. Each sample's diagonal contribution is ||X_i||^2 times
% the squared Frobenius norm of its whitened active-edge map per mask.
edge=find(any(m.C~=0,1));
[a,b]=ind2sub([r s],edge);
U=full(m.A(:,a));V=full(bsxfun(@plus,m.B(1:n,b),m.B(end,b)));
L=U'*U;Z=bsxfun(@minus,V,mean(V,1));
G=L.*(V'*V+h.rho*(Z'*Z))+h.delta*eye(numel(edge));
[patterns,~,groups]=unique(full(m.C(:,edge)~=0),'rows');
tr=zeros(n,1);
for j=1:size(patterns,1)
    I=patterns(j,:);if ~any(I),continue;end
    R=chol(G(I,I));F=R\eye(nnz(I));
    J=V(:,I);
    tr=tr+sum((J*(L(I,I).*(F*F'))).*J,2).*sum(X(:,groups==j).^2,2);
end
assert(abs(sum(tr)*h.scale/h.dual_rows-h.lambda)<1e-6*h.lambda);
scale=h.scale*sum(tr)/(w'*tr);
[weighted,g]=mlpc_recovery_v10(base,bsxfun(@times,X,sqrt(w)),...
    bsxfun(@times,Y,sqrt(w)),h.rho,scale);
assert(abs(h.lambda-g.lambda)<1e-6*h.lambda);
% Shrink toward the actual global row, never mixing the local supports.
q=weighted;gain=.2;q.B(1:n,:)=gain*weighted.B(1:n,:);
assert(isequal(q.A,m.A)&&isequal(q.B~=0,m.B~=0)&&isequal(q.C~=0,m.C~=0));
info=struct('fit',h,'robust',g,'weight',w,'gain',gain);
end
