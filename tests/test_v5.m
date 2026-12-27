function test_v5()
%TEST_V5 Independent low-score checks and packed sparse inference.
old=rng;restore=onCleanup(@()rng(old)); %#ok<NASGU>
rng(873,'twister');X=sparse(rand(230,33)<.2);X(76,:)=0;
Y=double(rand(230,9)<.35);Y(:,end-1:end)=0;
Q=X(51:75,:);V=Y(51:75,:);T=X(76:end,:);
X=X(1:50,:);Y=Y(1:50,:);
state=rng;[p,h,base]=mlpc_train_v5('medical',X,Y,Q,V);
assert(isequal(state,rng));
[quality,i]=max(h.tail.quality);recipe={'tail4','tail5'};
assert(isequal(p.recipe,recipe{i})&&p.quality==quality);
assert(isequal(p.rule,h.tail.rules{i})&&isequal(p.model,base.model));
assert(isequal(predict_v5(p,Q),h.tail.validation(:,:,i)));
q=mlpc_tail_v5_terms(base,X,Y);q.recipe='tail5';
f=sum(X,1)';m=sum(Y,1);w=X'*Y;
weight=w.*max(0,log((.1+w)./(.1+f*m/size(X,1))))./((.1+full(f)).^.3*(1+m).^.7);
assert(norm(weight-full(q.tail),'fro')<1e-10);
raw=mlpc_rank_infer(q,T);[s,b,z]=predict_v5(q,T);
assert(all(isfinite(s(:)))&&isequal(b,mlpc_decide(s,q.rule)));
assert(isequal(s(:,end-1),s(:,end))&&nnz(q.tail(:,end-1:end))==0);
seen=repmat(q.count>0,size(T,1),1);hi=seen & raw>=q.cap;lo=seen & ~hi;
assert(isequal(s(hi),raw(hi))&&all(s(lo)>=raw(lo))&&all(s(lo)<=q.cap));
assert(max(abs(mlpc_tail_v5_adjust(q,T(3,:),raw(3,:))-s(3,:)))<1e-12);
% For deterministic per-query iteration counts use the streaming option.
stream=compile_v5(q,true);batch=stream(T);
assert(max(abs(stream(T(3,:))-batch(3,:)))<1e-12);
assert(norm(s-z.globalScores-z.local-z.offset,'fro')<1e-10);
% No cold columns. Inference does not depend on any neighbor index.
q0=q;q0.count(end-1:end)=1;q0=rmfield(q0,{'index','idf','extraLabels'});
w0=mlpc_tail_v5_adjust(q0,T,raw);assert(isequal(w0(seen),s(seen)));

% Force the packed path even for this small synthetic test.
u=mlpc_sparse_train(X,Y,Q,V,struct('max_iter',2,'cold',true));
u.model.C=sparse(u.model.C);u.recipe='sparse';
plain=compile_v4(u);fast=compile_v5(u);
u.model.C(:)=0;
for n=[1 31 127 128 155]
    [a,b,z]=plain(T(1:n,:));[c,d,t]=fast(T(1:n,:));
    assert(max(abs(a(:)-c(:)))<1e-10&&isequal(b,d)&&isequal(z.indices,t.indices));
    assert(norm(z.local-t.local,'fro')<1e-10);
end
disp('PASS V5 validation choice, log-lift, cold labels and both sparse prediction paths.');
end
