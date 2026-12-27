function test_yeast_v5()
%TEST_YEAST_V5 Verify adaptive neighbors, sparse TT and calibration isolation.
old=rng;restore=onCleanup(@()rng(old)); %#ok<NASGU>
rng(257,'twister');n=51;l=6;
X=randn(n,103);X(1,:)=0;X(2:7,:)=repmat(X(8,:),6,1);
Y=double(rand(n,l)>.6);Y(:,end)=0;
[Z,~,f]=mlpc_yeast_v5_map(X,struct(),Y);
assert(size(Z,2)==10*l+l*(l+1)/2+1 && all(isfinite(Z(:))));

% Brute-force regression on the other n-1 labels, including duplicate rows.
U=f.base.center{2};R=zeros(n,l);
for i=1:n
    ids=[1:i-1,i+1:n];
    d=max(0,1-U(i,:)*U(ids,:)');
    ordered=sort(d);w=max(1e-8,ordered(5));
    assert(abs(w-f.width(i))<1e-12);
    d=d./sqrt(w*f.width(ids)');
    a=exp(-4*(d-min(d)));
    R(i,:)=a*Y(ids,:)/sum(a);
end
C=(R-mean(R,1))./max(std(R,0,1),1e-8);
assert(norm(Z(:,8*l+(1:l))-sqrt(2)*C,'fro')<1e-7);

Q=randn(17,103);V=double(rand(17,l)>.6);
[p,h]=mlpc_yeast_v5(X,Y,Q,V);
q=mlpc_yeast_v5(X,Y,Q,1-V);
assert(isequal(p.model,q.model) && isequal(p.features,q.features));
assert(all(diff(h.objective)<=1e-9) && isfinite(p.quality));
for k='ABC'
    B=p.model.(k);B=B(any(B,2),:);
    assert(~isempty(B) && nnz(B)/numel(B)<=.25+(k=='B')/12+1e-10);
end
T=randn(7,103);[S,J,parts]=mlpc_yeast_v5_infer(p,T);
assert(norm(S-(parts.globalScores+parts.local+parts.offset),'fro')<1e-10);
assert(isequal(J,mlpc_decide(S,p.rule)));
Zq=mlpc_yeast_v5_map(T,p.features);
scores=[Zq*p.scale,.2*ones(size(T,1),1)]*p.model.C;
local=mlpc_contract(scores,parts.Bquery,size(p.model.A,2))*p.model.A';
assert(norm(parts.local-local,'fro')<1e-10);
assert(isequal(parts.Bquery,parts.rawBquery*p.gain));
assert(norm(mlpc_yeast_v5_infer(p,T(2,:))-S(2,:))<1e-8);
fprintf('PASS Yeast V5 adaptive neighbors, sparse TT, isolation and singleton inference.\n');
end
