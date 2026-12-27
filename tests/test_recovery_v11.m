function test_recovery_v11()
%TEST_RECOVERY_V11 Dense primal check, mask tests and oracle rank identities.
prior=rng;guard=onCleanup(@()rng(prior)); %#ok<NASGU>
rng(60751,'twister');
d=7;r=3;s=3;n=6;l=4;
X=randn(n,d);Y=randn(n,l);
m=struct('A',randn(l,r),'B',randn(n+1,s),'C',randn(d,r*s));
m.B(1,:)=0;m.B(2,:)=-m.B(end,:);m.B(3,1)=0;
m.C(:,[2,7])=0;m.C(1:3,4)=0;m.C(4,:)=0;
[z,h,p,w]=mlpc_recovery_v11(m,X,Y);
assert(isequal(p,mlpc_recovery_v10(m,X,Y)));
assert(isequal(z.A,m.A)&&isequal(z.C,w.C)&&isequal(z.B(end,:),m.B(end,:)));
assert(isequal(z.B(1:n,:),.2*m.B(1:n,:))&&isequal(z.C~=0,m.C~=0));
[H,P,R]=design(m,X);
G=R'*R+h.fit.rho*(P'*P)+h.fit.delta*eye(nnz(m.C));
% Compute the first global predictions using only the last sample row.
a=p;a.B(1:n,:)=0;
D=design(a,X);
common=reshape(D*p.C(p.C~=0),n,l);
e=sqrt(sum((common-Y).^2,2)./sum(X.^2,2));
weights=max(.2,min(5,median(e)./e));
assert(norm(weights-h.weight)<1e-9);
J=diag(repmat(weights,l,1));
t=(H'*J*H+h.fit.lambda*G)\(H'*J*Y(:));
assert(norm(w.C(m.C~=0)-t)<1e-7*max(1,norm(t)));
% A permuted ordering and relabeling leave the model equivalent.
ix=randperm(n);jx=randperm(l);
b=m;b.A=b.A(jx,:);b.B=b.B([ix n+1],:);
u=mlpc_recovery_v11(b,X(ix,:),Y(ix,jx));
assert(norm(u.C-z.C,'fro')<1e-7);
for shared=0:1
    if shared,m.C(:,4)=0;m.C(4,:)=m.C(5,:);end
    dim=diagnose_recovery_v11(struct('seed',1,'panel',1),struct('truth',m));
    [A,~,F]=design(m,X);
    assert(rank(A)<=dim.single_rank_cap && rank(F)==dim.full_probe_rank);
    assert(dim.shared_mask==shared && dim.true_active==nnz(m.C));
    if shared,assert(dim.single_rank_cap==rank(A));end
end
% The first reported arm must match the original V10 stage exactly.
[v,t0]=run_recovery_v10('',60755,'figure',2);
[c,t1]=run_recovery_v11(60755,'figure',2);
assert(numel(c)==16);
for j=1:4
    k=4*j-3;
    assert(isequal(t0(3*j).aligned,t1(k).aligned));
    assert(c(k).probe_rel_rmse==v(3*j).probe_rel_rmse);
    assert(c(k).shared_mask==1 && c(k).true_active>c(k).single_rank_cap);
end
disp('PASS V11 sparse recovery, robust primal reference, rank limits and V10 parity.');
end

function [D,V,E]=design(m,X)
[n,d]=size(X);[l,r]=size(m.A);s=size(m.B,2);
edge=find(m.C~=0);p=numel(edge);
D=zeros(n*l,p);E=zeros(n*l*d,p);V=zeros(n*l*d,p);
for j=1:p
    [col,a,b]=ind2sub([d,r,s],edge(j));
    h=(m.B(1:n,b)+m.B(end,b))*m.A(:,a)';
    F=bsxfun(@times,X(:,col),h);D(:,j)=F(:);
    idx=(col-1)*n*l+(1:n*l);E(idx,j)=h(:);
    h=bsxfun(@minus,h,mean(h,1));V(idx,j)=h(:);
end
end
