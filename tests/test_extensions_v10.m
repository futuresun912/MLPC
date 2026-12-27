function test_extensions_v10()
%TEST_EXTENSIONS_V10 The estimator must be independent of validation labels.
old=rng;guard=onCleanup(@()rng(old)); %#ok<NASGU>
rng(1234,'twister');
X=randn(60,103);Q=randn(14,103);T=randn(5,103);
Y=double(rand(60,6)<.4);V=double(rand(14,6)<.3);
Y(:,1)=1;Y(:,5:6)=0;Y(7,5)=1;
[p,h,base]=mlpc_yeast_v10(X,Y,Q,V);
[q,k]=mlpc_yeast_v10(X,Y,Q,1-V);
assert(isequaln(p.model,q.model)&&isequaln(p.model,base.model));
assert(isequaln(p.smoother,q.smoother)&&isequaln(h.scores,k.scores));
assert(isequal(find(p.smoother.rare),5));
[S,H,F,D]=mlpc_yeast_v10_infer(p,T);
assert(isequal(S,F+D)&&isequal(H,mlpc_decide(S,p.rule)));
assert(nnz(D(:,[1:4,6]))==0 && norm(D(:,5))>0);
A=X(:,80:end);A=bsxfun(@rdivide,A,sqrt(sum(A.^2,2)));
W=exp(8*(A*A'));W(1:61:end)=0;
v=W*Y(:,5)./sum(W,2);
U=T(:,80:end);U=bsxfun(@rdivide,U,sqrt(sum(U.^2,2)));
K=exp(8*(U*A'));
expected=.16*std(Y(:,5),1)*(K*Y(:,5)./sum(K,2)-mean(v))/std(v,1);
assert(norm(D(:,5)-expected)<1e-10);
assert(norm(mlpc_yeast_v10_infer(p,T(2,:))-S(2,:))<1e-9);
X=X(:,1:9);Q=Q(:,1:9);T=T(:,1:9);V(:,1)=1;
o=struct('mode','global','map',1,'seed',17,'max_iter',2);
a=mlpc_sparse_train(X,Y,Q,V,o);
assert(a.rule.atleastone);
b=mlpc_local_v4(a,X,Y,[],[],.25);
assert(b.local_gain==.25&&isequal(b.rule,a.rule));
assert(all(all(isfinite(mlpc_local_v4_infer(b,T)))));
b.recipe='local4';
c=refit_v10('emotions',[X;Q],[Y;V],b,17);
assert(c.model.n==74&&c.local_gain==.25&&isequal(b.rule,c.rule));
assert(all(all(isfinite(predict_v7(c,T)))));
try
    mlpc_local_v4(a,X,Y,Q,V,.25);
    error('unexpected validation inputs');
catch err
    assert(strcmp(err.identifier,'MLPC:local'));
end
fprintf('PASS V10 rare-label correction, query independence and frozen refit.\n');
end
