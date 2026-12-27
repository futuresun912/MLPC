function test_yeast_v4()
%TEST_YEAST_V4 Check fast leave-one-out features against explicit refits.
old=rng;restore=onCleanup(@()rng(old)); %#ok<NASGU>
rng(204,'twister');n=53;l=6;
X=randn(n,103);X(1,:)=0;X(2,:)=X(3,:);
Y=double(rand(n,l)>.6);Y(:,end)=0;
[Z,~,f]=mlpc_yeast_v4_map(X,struct(),Y);
K=cell(1,8);
for j=1:4
    A=f.center{j};D=zeros(n);
    for i=1:n,D(:,i)=sum(abs(A-A(i,:)),2);end
    K{j}=exp(-(4+(j<3))*D/median(D(:)));
end
K{5}=.65*K{1}+.35*K{2};
G=f.center{1}*f.center{1}'-1;H=f.center{2}*f.center{2}'-1;
K{6}=exp(6*G);K{7}=exp(6*H);K{8}=exp(4*G+2*H);
R=zeros(size(Z));
for i=1:n
    use=[1:i-1,i+1:n];
    T=Y(use,:)-mean(Y(use,:),1);
    for j=1:8
        W=(K{j}(use,use)+f.reg*eye(n-1))\T;
        R(i,(j-1)*l+(1:l))=K{j}(i,use)*W;
    end
end
R=R./max(std(R,0,1),1e-8);
R=R./max(1e-5,std(R,0,2)).^.3;
R=(R-mean(R,1))./max(1e-8,std(R,0,1));
assert(norm(Z-R,'fro')<1e-8);
Q=randn(16,103);V=double(rand(16,l)>.6);
[p,h]=mlpc_yeast_v4(X,Y,Q,V);
q=mlpc_yeast_v4(X,Y,Q,1-V);
assert(isequal(p.model,q.model) && isequal(p.features,q.features));
assert(all(diff(h.objective)<=1e-9) && isfinite(p.quality));
for k='ABC'
    B=p.model.(k);B=B(any(B,2),:);
    assert(~isempty(B) && nnz(B)/numel(B)<=.25+(k=='B')/12+1e-10);
end
U=randn(7,103);[S,J,parts]=mlpc_yeast_v4_infer(p,U);
assert(norm(S-(parts.globalScores+parts.local+parts.offset),'fro')<1e-10);
assert(isequal(J,mlpc_decide(S,p.rule)));
Zq=mlpc_yeast_v4_map(U,p.features);
T=[Zq*p.scale,.2*ones(size(U,1),1)]*p.model.C;
local=mlpc_contract(T,parts.Bquery,size(p.model.A,2))*p.model.A';
assert(norm(parts.local-local,'fro')<1e-10);
assert(isequal(parts.Bquery,parts.rawBquery*p.gain));
assert(norm(mlpc_yeast_v4_infer(p,U(2,:))-S(2,:))<1e-8);
fprintf('PASS Yeast V4: explicit leave-one-out, sparse cores, validation isolation and singleton prediction.\n');
end
