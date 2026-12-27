function test_residual()
%TEST_RESIDUAL Compare collapsed TT scores to the anchored predictions.
before=rng;restore=onCleanup(@()rng(before)); %#ok<NASGU>
rng(803,'twister');
for mode=1:3
    X=randn(67,12);Y=double(rand(67,8)>.73);
    if mode==3,X=sparse(X.*(X>.8));Y(:,end)=0;end
    o=struct('mode','global','map',1+(mode==2),'cold',mode==3,'max_iter',4);
    train=X(1:40,:);val=X(41:55,:);T=X(56:end,:);
    y=Y(1:40,:);v=Y(41:55,:);
    a=mlpc_sparse_train(train,y,val,v,o);
    state=rng;
    [p,h,f]=mlpc_residual_train(a,train,y,val,v);
    [b,t,bfixed]=mlpc_residual_train(a,train,y,val,1-v);
    assert(isequal(state,rng)&&isequal(f.model.B,bfixed.model.B));
    for i=1:3
        assert(all(diff(h.fits{i}.objective)<=1e-10));
        assert(isequal(h.fits{i},t.fits{i}));
    end
    assert(h.log(h.choice,3)>=max(h.log(:,3))-1e-12);
    assert(p.local_gain>=0&&p.local_gain<=.2&&b.local_gain>=0);
    G=mlpc_sparse_infer(a,T);
    for fit={p,f}
        model=fit{1}.model;
        [S,H,w]=mlpc_sparse_infer(fit{1},T);
        local=w.local;local(:,fit{1}.unseen)=0;
        assert(norm(S-G-local,'fro')<=1e-10);
        assert(isequal(H,mlpc_decide(S,a.rule)));
        assert(all(sum(model.B~=0,2)*3<=size(model.B,2)));
        assert(all(sum(model.C~=0,2)*4<=size(model.C,2)));
        assert(nnz(model.A)*4<=size(model.A,2)*nnz(any(model.A,2)));
    end
    assert(norm(mlpc_sparse_infer(p,val)-h.scores(:,:,h.choice),'fro')<1e-11);
    rejected=false;
    try
        mlpc_residual_fit(a,flipud(train),flipud(y),0);
    catch err
        rejected=strcmp(err.identifier,'MLPC:order');
    end
    assert(rejected);
end
disp('PASS residual transfer, TT identity, support, selection, training order and validation isolation.');
end
