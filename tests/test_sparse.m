function test_sparse()
%TEST_SPARSE Check compression, objectives, support budgets and inference.
initial=rng;cleanup=onCleanup(@()rng(initial)); %#ok<NASGU>
rng(424,'twister');
n=31;r=7; X=[randn(n,16) ones(n,1)];Y=double(rand(n,r)>.65);
X(:,2)=0;N=X(:,1:end-1);Y(:,end)=0;
for mode={'joint','global','local'}
    for pair={[2 2],[2 1],[1 2],[1 1],[0 0]}
        pq=pair{1};opt=struct('mode',mode{1},'max_iter',8,'tol',1e-6,'seed',84);
        if pq(1)==0,opt.penalty='ridge';else,opt.p=pq(1);opt.q=pq(2);end
        before=rng;
        [m,h]=mlpc_sparse_fit(sparse(X),Y,N,opt);
        assert(isequal(before,rng)&&all(diff(h.objective)<=1e-11));
        assert(all(isfinite(h.objective))&&h.objective(end)<=h.objective(1));
        % Use a slow explicit contraction independent of the packed updates.
        T=zeros(n,r);
        for i=1:n
            for j=1:size(X,2)
                T(i,:)=T(i,:)+X(i,j)*(m.B(i,:)+m.B(end,:))*reshape(m.C(j,:),r,[])'*m.A';
            end
        end
        assert(abs(norm(T-Y,'fro')^2-h.loss)<1e-8);
        expected=[m.opt.lambda2*mlpc_penalty(m.A,m.opt),m.opt.lambda2*mlpc_penalty(m.B,m.opt),...
                  m.opt.lambda1*mlpc_penalty(m.C,m.opt)];
        assert(norm(expected-h.regularizers)<1e-8);
        assert(abs(h.objective(end)-h.loss-sum(expected))<1e-8);
        assert(nnz(m.A)*4<=r*nnz(any(m.A,2))&&all(sum(m.B~=0,2)*3<=size(m.B,2)));
        assert(all(sum(m.C~=0,2)*4<=size(m.C,2)));
        if strcmp(mode{1},'global'),assert(~any(any(m.B(1:n,:))));end
        if strcmp(mode{1},'local'),assert(~any(m.B(end,:)));end
        [S,P]=mlpc_predict(m,X(1:7,:),N(1:7,:));
        m.C=sparse(m.C);
        [S2,P2]=mlpc_predict(m,sparse(X(1:7,:)),sparse(N(1:7,:)));
        assert(norm(S2-S,'fro')<1e-7&&norm(P2.local-P.local,'fro')<1e-7);
    end
end
for map=1:3
    A=X(1:20,:);V=X(21:25,:);Q=X(26:end,:);
    o=struct('max_iter',4,'map',map);
    p=mlpc_sparse_train(A,Y(1:20,:),V,Y(21:25,:),o);
    q=mlpc_sparse_train(A,Y(1:20,:),-2*V,1-Y(21:25,:),o);
    [S,H,w]=mlpc_sparse_infer(p,Q);
    assert(isequal(S,mlpc_sparse_infer(q,Q)));
    assert(isequal(H,mlpc_decide(S,p.rule)));
    assert(norm(S-w.globalScores-w.local-w.offset,'fro')<1e-9);
end
A=sparse(abs(A));V=sparse(abs(V));Q=sparse(abs(Q));
o=struct('max_iter',4,'cold',true);
p=mlpc_sparse_train(A,Y(1:20,:),V,Y(21:25,:),o);
Q(1,:)=0;Q(2,:)=0;Q(2,2)=1;
S=mlpc_sparse_infer(p,Q);
assert(S(1,end)==0&&S(2,end)>0&&max(S(:,end))<=1/22);
prior=mlpc_term_prior();assert(isequal(size(prior),[1449 45])&&all(any(prior,1)));
assert(isequal(full(mlpc_term_prior({'cough','xyz'},{'786_2','none'})),[1 0;0 0]));
disp('PASS constrained MLPC: support, sparse/dense Gram, explicit loss, 4 penalties, controls, calibration isolation.');
end
