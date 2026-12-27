function test_sparse_v11()
%TEST_SPARSE_V11 Verify sparse products, tie order and full-pipeline scores.
old=rng;guard=onCleanup(@()rng(old)); %#ok<NASGU>
rng(2657,'twister');
native=exist('mlpc_sparse_v11_mex','file')==3;
if native
    for dims={[1 3 1 1],[5 6 0 5],[45 31 65 16],[105 87 518 5],[66 9 8 32]}
        d=dims{1};m=d(1);r=d(2);n=d(3);k=d(4);
        A=sprandn(m,r,.31);X=sprandn(r,n,.41);
        if m>1,A(2,:)=A(1,:);end
        if n>0,X(:,1)=0;end
        if n>1,X(:,2)=-A(1,:)';end
        P=full(A*X);Z=mlpc_sparse_v11_mex(A,X,0);
        assert(norm(P-Z,'fro')<1e-11);
        [I,W]=mlpc_sparse_v11_mex(A,X,k);
        for h=1:k
            if n==0,continue;end
            [v,j]=max(P,[],1);
            assert(isequal(I(:,h),j')&&norm(W(:,h)-max(0,v'))<1e-12);
            P(sub2ind(size(P),j,1:n))=-inf;
        end
    end
    for bad={-1,NaN,33,Inf,1.5}
        try
            [~,~]=mlpc_sparse_v11_mex(A,X,bad{1});
            error('expected rejection');
        catch e
            assert(strcmp(e.identifier,'MLPC:sparseKernel'));
        end
    end
end
x=sprand(112,71,.22);y=double(rand(112,6)<.35);
before=rng;
[p,info]=mlpc_pipeline(x(1:77,:),y(1:77,:),x(78:97,:),y(78:97,:));
assert(isequal(before,rng)&&info.fitRows==77&&info.selectedOn==20);
F=compile_v11(p,true);Q=x(98:end,:);Q(1,:)=0;Q(3,:)=Q(2,:);
[S,H,P]=mlpc_infer(p,Q);
[Z,D,R]=F(Q);
assert(max(abs(Z(:)-S(:)))<1e-10&&isequal(H,D)&&isequal(P.indices,R.indices));
assert(norm(F(Q(3,:))-Z(3,:))<1e-10);
% Explicit sparse storage exercises the packed contraction even on a toy fit.
p.model.C=sparse(p.model.C);F=compile_v11(p,true);
assert(norm(F(Q)-S,'fro')<1e-9);
p.model.B(:)=0;
assert(norm(F(Q)-S,'fro')<1e-9);
for name={'joint','exclusive'}
    [m,check]=mlpc_pipeline(x(1:77,:),y(1:77,:),x(78:97,:),y(78:97,:),name{1});
    predict=compile_v11(m,true);
    if strcmp(name{1},'joint')
        ref=mlpc_joint_v11_infer(m,Q);
        assert(check.structural);
    else
        ref=mlpc_infer(m,Q);
        assert(~check.structural && m.feasible==(check.allGroups && check.budgetMet));
    end
    assert(norm(predict(Q)-ref,'fro')<1e-9);
end
fprintf('PASS V11 sparse search and prediction. Native enabled = %d\n',native);
end
