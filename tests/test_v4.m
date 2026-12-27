function test_v4()
%TEST_V4 Low-score mapping, cold labels and immutable inference.
old=rng;restore=onCleanup(@()rng(old)); %#ok<NASGU>
rng(900,'twister');X=sparse(rand(86,31)<.2);X(3,:)=0;
Y=double(rand(86,9)<.3);Y(:,1)=1;Y(:,end-1:end)=0;
Q=X(51:68,:);V=Y(51:68,:);T=X(69:end,:);
X=X(1:50,:);Y=Y(1:50,:);
for name={'medical','genbase','genbase_control'}
    state=rng;[p,h]=mlpc_train_v4(name{1},X,Y,Q,V);
    assert(isequal(state,rng));
    f=compile_v4(p);
    for i=[1 3 18]
        [s,k,z]=predict_v4(p,T(1:i,:));[a,b,w]=f(T(1:i,:));
        assert(isequaln(s,a)&&isequaln(k,b)&&isequaln(z,w));
        assert(norm(s-z.globalScores-z.local-z.offset,'fro')<1e-10);
    end
    if strcmp(name{1},'medical')
        assert(isequal(s(:,end),s(:,end-1))&&all(isfinite(s(:))));
        assert(all(diff(h.objective)<=1e-10));
        raw=mlpc_rank_infer(p,T);assert(isequal(raw(raw>=p.cap),s(raw>=p.cap)));
        J=raw<p.cap;J(:,end-1:end)=false;
        assert(all(raw(J)<=s(J))&&all(s(J)<=p.cap));
        assert(isequal(mlpc_tail_v4_adjust(p,T,raw),s));
        assert(nnz(p.tail(:,end-1:end))==0);
        % Association weights are independent of every validation label.
        q=mlpc_tail_v4(X,Y,Q,1-V,17);assert(isequal(q.tail,p.tail));
    end
    p.model.A(:)=0;
    assert(isequal(f(T),s)); % Mutating the caller cannot stale the cache.
end
disp('PASS V4 low-score link, identical cold columns, sparse geometry and frozen closures.');
end
