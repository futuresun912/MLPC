function [q,info]=mlpc_recovery_v10(m,X,Y,rho,scale)
%MLPC_RECOVERY_V10 Refit C on its estimated support with map shrinkage.
%   [q,trace]=mlpc_recovery_v10(m,X,Y)
% For a small synthetic fit, write W_i for the label-by-feature coefficient
% map from A, C and B_i+B_global. Penalize both sum_i ||W_i||_F^2 and
% rho * sum_i ||W_i-mean(W)||_F^2. Use an isotropic stabilizer on C.
% No known support or population coefficients enter this second stage.
% rho=0 and scale=1 recover the V6 prediction-space ridge criterion.
% This objective differs from Eq. 14. A and B stay fixed.
if nargin<4,rho=10;end
if nargin<5,scale=.25;end
assert(isnumeric(rho)&&isscalar(rho)&&isreal(rho)&&isfinite(rho)&&rho>=0);
assert(isnumeric(scale)&&isscalar(scale)&&isreal(scale)&&isfinite(scale)&&scale>0);
[n,d]=size(X);r=size(m.A,2);s=size(m.B,2);
assert(n>0 && d>0 && size(m.B,1)==n+1 && isequal(size(m.C),[d,r*s]));
assert(isequal(size(Y),[n size(m.A,1)]) && isreal(Y) && isreal(X));
assert(all(isfinite(X(:))) && all(isfinite(Y(:))));
mask=m.C~=0;
edge=find(any(mask,1));assert(~isempty(edge));
[ia,ib]=ind2sub([r s],edge);
U=full(m.A(:,ia));
V=full(bsxfun(@plus,m.B(1:n,ib),m.B(end,ib)));
V0=bsxfun(@minus,V,mean(V,1));
G=(U'*U).*(V'*V+rho*(V0'*V0));
delta=1e-7*max(eps,trace(G)/numel(edge));
% At each sample reduce the labels to their reachable space. This ignores
% a constant residual in both reported objective values, independent of C.
design=cell(n,1);target=cell(n,1);index=cell(n,1);
for i=1:n
    H=bsxfun(@times,U,V(i,:));
    basis=orth(H);
    design{i}=basis'*H;
    target{i}=basis'*Y(i,:)';
    index{i}=i*ones(size(basis,2),1);
end
P=vertcat(design{:});y=vertcat(target{:});sample=vertcat(index{:});
assert(~isempty(y));
% Repeated masks share a whitening factor. In whitened coordinates the
% design has rows kron(P_i/R,X_i). Its dual Gram is the Hadamard product
% of two much smaller Grams. Do not materialize the Kronecker rows.
[patterns,~,group]=unique(full(mask(:,edge)),'rows');
k=size(patterns,1);R=cell(k,1);H=R;
K=zeros(numel(y));fitted=zeros(numel(y),1);initial=0;
for j=1:k
    I=group==j;J=patterns(j,:);
    if ~any(J),continue;end
    R{j}=chol(G(J,J)+delta*eye(nnz(J)));
    H{j}=P(:,J)/R{j};
    T=X(:,I);F=T*T';
    K=K+(H{j}*H{j}').*F(sample,sample);
    C=m.C(I,edge(J))*R{j}';
    fitted=fitted+sum((X(sample,I)*C).*H{j},2);
    initial=initial+sum(C(:).^2);
end
lambda=scale*trace(K)/numel(y);
assert(lambda>0 && isfinite(lambda));
alpha=(K+lambda*eye(size(K)))\y;
q=m;
for j=1:k
    I=group==j;J=patterns(j,:);
    if ~any(J),continue;end
    Z=X(sample,I)'*bsxfun(@times,H{j},alpha);
    q.C(I,edge(J))=Z/R{j}';
end
a=sum((fitted-y).^2)+lambda*initial;
b=sum((K*alpha-y).^2)+lambda*(alpha'*K*alpha);
info=struct('lambda',lambda,'rho',rho,'scale',scale,'delta',delta,...
    'objective',[a;b],'n_iter',1,'dual_rows',numel(y),'active',nnz(mask));
assert(b<=a+1e-8*max(1,a) && ~any(q.C(~mask)) && all(isfinite(q.C(:))));
end
