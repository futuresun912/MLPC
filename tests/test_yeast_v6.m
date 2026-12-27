function test_yeast_v6()
%TEST_YEAST_V6 Implications, pooling, calibration isolation and V5 control.
old=rng;restore=onCleanup(@()rng(old)); %#ok<NASGU>
rng(64,'twister');n=170;l=7;
X=randn(n,103);Y=double(rand(n,l)>.6);
Y(:,5:7)=0;Y(1:6,5)=1;Y(1:4,6)=1;
Y(1:6,1:2)=1;Y(1:6,3:4)=0;Y(:,4)=1;
Q=randn(31,103);V=double(rand(31,l)>.6);
state=rng;
[p,h,prev]=mlpc_yeast_v6(X,Y,Q,V);
assert(isequal(state,rng)&&all(diff(h.objective)<=1e-9));
assert(isequal(find(p.link.parents(:,5)),[1;2]));
assert(nnz(p.link.parents)==2 && all(p.link.sigma(5:7)==0));
q=mlpc_yeast_v6(X,Y,Q,1-V);
assert(isequal(q.link,p.link)&&isequal(q.features,p.features)&&isequal(q.model,p.model));
v5=mlpc_yeast_v5(X,Y,Q,V);
assert(isequal(prev,v5)&&isequal(p.model,v5.model));
T=randn(9,103);
[S,H,parts,base]=mlpc_yeast_v6_infer(p,T);
assert(isequal(base,mlpc_yeast_v5_infer(v5,T)));
assert(isequal(h.scores,mlpc_yeast_v6_infer(p,Q)));
assert(norm(S-parts.globalScores-parts.local-parts.offset,'fro')<1e-10);
assert(isequal(H,mlpc_decide(S,p.rule)));
Z=mlpc_yeast_v5_map(T,p.features);
% Both all-one and all-zero columns must stay zero after centering.
assert(nnz(Z(:,[4:l:9*l,7:l:9*l]))==0);
query=mlpc_yeast_v5_map(T(4,:),p.features);
assert(norm(query-Z(4,:))<1e-10);
K=mean(reshape(Z(:,1:8*l),size(T,1),l,8),3);
M=.8*K+.2*Z(:,8*l+(1:l))/sqrt(2);
M=(M-p.features.pool.mu)./p.features.pool.sd;
M(:,5:7)=0;
q0=mean(Y,1);expected=q0+.75*(base-q0+.2*M.*std(Y));
assert(norm(parts.preLink-expected,'fro')<1e-10);
assert(norm(parts.pooled-.2*M.*std(Y),'fro')<1e-10);
expected(:,5)=expected(:,5)+.12*(min(expected(:,1:2),[],2)-min(q0(1:2)));
assert(norm(expected-S,'fro')<1e-10);
stream=p;stream.model.fixedWeber=true;
out=mlpc_yeast_v6_infer(stream,T);
assert(norm(out(4,:)-mlpc_yeast_v6_infer(stream,T(4,:)))<1e-10);
fprintf('PASS V6 Yeast pooling, rare-label evidence, calibration and V5 controls.\n');
end
