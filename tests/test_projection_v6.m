function test_projection_v6()
%TEST_PROJECTION_V6 Compare whitened dual fit to an explicit primal solve.
state=rng;restore=onCleanup(@()rng(state)); %#ok<NASGU>
rng(597,'twister');n=13;d=9;l=5;
m=struct('A',randn(l,3),'B',randn(n+1,4),'C',randn(d,12));
edge=[1 3 5 6 7 12];m.C(:,setdiff(1:12,edge))=0;
X=randn(n,d);Y=randn(n,l);
[q,h]=mlpc_refine_core_v6(m,X,Y);
assert(isequal(m.A,q.A)&&isequal(m.B,q.B)&&isequal(m.C~=0,q.C~=0));
Z=zeros(n*l,d*numel(edge));G=zeros(d*numel(edge));
for i=1:n
    H=kron(m.B(i,:)+m.B(end,:),m.A);
    D=kron(H(:,edge),eye(d));
    G=G+D'*D;
    Z((i-1)*l+(1:l),:)=kron(H(:,edge),X(i,:));
end
w=(Z'*Z+h.lambda*(G+h.delta*eye(size(G))))\(Z'*reshape(Y',[],1));
assert(norm(w-reshape(q.C(:,edge),[],1))<1e-9);
assert(h.objective(2)<=h.objective(1));
m.C(2,edge(1))=0;m.C(4,:)=0;
[q,h]=mlpc_refine_core_v6(m,X,Y);
active=reshape(m.C(:,edge)~=0,[],1);
Z=Z(:,active);G=G(active,active);
w=(Z'*Z+h.lambda*(G+h.delta*eye(nnz(active))))\(Z'*reshape(Y',[],1));
assert(norm(w-q.C(m.C~=0))<1e-9 && all(q.C(m.C==0)==0));
disp('PASS V6 fixed-support refit against explicit coefficient regression.');
end
