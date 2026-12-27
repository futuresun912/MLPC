function test_recovery_v10()
%TEST_RECOVERY_V10 Compare the structured solve to a dense primal reference.
prior=rng;guard=onCleanup(@()rng(prior)); %#ok<NASGU>
rng(52003,'twister');
d=5;r=3;s=4;n=6;l=4;
X=randn(n,d);Y=randn(n,l);
m=struct('A',randn(l,r),'B',randn(n+1,s),'C',randn(d,r*s));
m.C(1,1:2:end)=0;m.C(2,1:2:end)=0;m.C(3,:)=0;
m.C(:,[2,6])=0;m.B(1,:)=-m.B(end,:);
[q,h]=mlpc_recovery_v10(m,X,Y);
assert(isequal(q.A,m.A)&&isequal(q.B,m.B)&&~nnz(q.C(m.C==0)));
% Build one column at a time from the active coefficients. D maps C to
% training scores. E stacks full maps. V stacks centered maps.
edge=find(m.C~=0);p=numel(edge);
D=zeros(n*l,p);E=zeros(n*l*d,p);V=zeros(n*l*d,p);
for j=1:p
    [col,a,b]=ind2sub([d,r,s],edge(j));
    P=(m.B(1:n,b)+m.B(end,b))*m.A(:,a)';
    F=bsxfun(@times,X(:,col),P);D(:,j)=F(:);
    idx=(col-1)*n*l+(1:n*l);E(idx,j)=P(:);
    P=bsxfun(@minus,P,mean(P,1));V(idx,j)=P(:);
end
G=E'*E+h.rho*(V'*V)+h.delta*eye(p);
z=(D'*D+h.lambda*G)\(D'*Y(:));
assert(norm(z-q.C(edge))<1e-8*max(1,norm(z)));
cost=@(c)norm(D*c-Y(:))^2+h.lambda*c'*G*c;
assert(abs(cost(m.C(edge))-cost(z)+diff(h.objective))<1e-8);
% A latent permutation cannot affect the gain or effective maps.
[codes,gain]=mlpc_contrast_recovery_v10(q);
jx=randperm(r);ix=randperm(s);
w=q;w.B=q.B(:,ix);w.A=q.A(:,jx);
core=reshape(q.C,d,r,s);w.C=reshape(core(:,jx,ix),d,r*s);
[c2,g2]=mlpc_contrast_recovery_v10(w);
assert(gain==g2&&isequal(codes(:,ix),c2));
assert(norm(mean(codes,1)-mean(q.B(1:n,:),1)-q.B(end,:))<1e-10);
% The isotropic limit at unit scale matches the earlier explicit design.
[u,h0]=mlpc_refine_core_v6(m,X,Y);
[v,h1]=mlpc_recovery_v10(m,X,Y,0,1);
assert(norm(u.C-v.C,'fro')<1e-8 && abs(h0.lambda-h1.lambda)<1e-9);
ix=randperm(n);jx=randperm(l);w=m;w.A=m.A(jx,:);w.B=m.B([ix n+1],:);
t=mlpc_recovery_v10(w,X(ix,:),Y(ix,jx));
assert(norm(t.C-q.C,'fro')<1e-8);
% Exact permutation baseline, verified by enumerating all 3! assignments.
w=m;w.B=m.B([1 2 3 end],:);v=q;v.B=w.B;
T=reference(w);W=reference(v);e=norm(T-W,'fro')/norm(T,'fro');
rec=struct('seed',1,'layout','toy','panel',1,'penalty','ridge','stage',3,'probe_rel_rmse',e);
di=diagnose_recovery_v10(rec,struct('truth',w,'aligned',v));
order=perms(1:3);risk=zeros(6,1);
for j=1:6,risk(j)=norm(T-W(order(j,:),:),'fro')^2/norm(T,'fro')^2;end
assert(abs(mean(risk)-di.permuted_rel_rms^2)<1e-10);
% Non-identifiability witness with the simulation dimensions. A complete
% feature slice of an active edge can move in null(X). This changes the
% population map while preserving both the support and the entire fit.
X0=randn(39,40);
base=struct('A',randn(4,2),'B',randn(40,2),'C',zeros(40,4));
base.C(:,2)=randn(40,1);
shift=base;N=null(X0);shift.C(:,2)=base.C(:,2)+N(:,1);
assert(isequal(shift.C~=0,base.C~=0));
assert(norm(X0*shift.C-X0*base.C,'fro')<1e-10);
assert(norm(reference(base)-reference(shift),'fro')>1e-4);
% Regression check for the default V9 path and callback. Short cap on a
% distinct test seed with the two simulated panels and both penalties.
[a,b]=run_recovery_v9('',52003,false,'figure',2);
[z,p]=run_recovery_v10('',52003,'figure',2);
assert(numel(a)==4 && numel(z)==12 && isequaln(b,p(1:3:end)));
for j=1:numel(a)
    k=1+3*(j-1);
    assert(isequaln(a(j),rmfield(z(k),{'stage','is_final'})));
    assert(isequal(p(k).aligned.C~=0,p(k+2).aligned.C~=0));
end
disp('PASS V10 paired recovery, permutation null, V9 identity and direct primal solve.');
end

function F=reference(m)
d=size(m.C,1);e=eye(d);n=size(m.B,1)-1;
F=zeros(n,d*size(m.A,1));
for j=1:n
    C=mlpc_contract(e*m.C,repmat(m.B(j,:)+m.B(end,:),d,1),size(m.A,2));
    W=m.A*C';F(j,:)=W(:)';
end
end
