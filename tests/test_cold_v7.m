function test_cold_v7()
%TEST_COLD_V7 Check direct primal cardinality on explicit quadratic features.
state=rng;guard=onCleanup(@()rng(state)); %#ok<NASGU>
rng(7509,'twister');N=28;D=11;M=257;
X=sparse(rand(N,D)<.2);Q=sparse(rand(M,D)<.25);Q(7,:)=0;X(4,:)=0;
Y=double(rand(N,5)<.3);Y(:,4:5)=0;
model=struct('n',N);p=struct('model',model,'count',sum(Y,1));
p=mlpc_cold_v7_fit(p,X,Y);
S=rand(M,5);S(:,4:5)=.4/(N+2);
T=mlpc_cold_v7_apply(p,Q,S);
assert(isequal(T(:,1:3),S(:,1:3)) && isequal(T(:,4),T(:,5)));
assert(all(T(:,4)>0 & T(:,4)<1/(N+2)));
assert(isequal(mlpc_cold_v7_apply(p,Q([],:),S([],:)),S([],:)));
F=full([X;Q]);F=F./max(eps,sqrt(sum(F.^2,2)));Z=zeros(N+M,D^2);
for i=1:N+M
    Z(i,:)=kron(F(i,:),F(i,:));
end
A=Z(1:N,:);u=Z(N+1:end,:)*((A'*A+.2*eye(D^2))\(A'*sum(Y,2)));
f=full(sum(X,1))';n=sum(Y,1);
E=max(0,X'*Y-f*n/N)./sqrt((1+f)*(1+n));
for i=[1 7 256 257]
    [~,j]=max(S(i,1:3));
    fraction=(.01+Q(i,:)*E(:,j))/(.01+Q(i,:)*max(E,[],2));
    odds=(.4/.6)*(.05+max(0,u(i)))^.75/fraction^.25;
    assert(abs(T(i,4)-odds/(1+odds)/(N+2))<1e-12);
    assert(norm(T(i,:)-mlpc_cold_v7_apply(p,Q(i,:),S(i,:)))<1e-12);
end
p.count=ones(1,5);
assert(isequal(mlpc_cold_v7_apply(p,Q,S),S));
disp('PASS V7 cardinality, empty inputs, singleton and zero-label ties.');
end
