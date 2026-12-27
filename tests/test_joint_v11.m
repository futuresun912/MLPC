function test_joint_v11()
%TEST_JOINT_V11 Local code fit, transfer, TT identity and isolation.
state=rng;guard=onCleanup(@()rng(state)); %#ok<NASGU>
rng(11023,'twister');
for k=1:3
    r=4+2*k;
    X=randn(41,12);Q=randn(13,12);T=randn(21,12);
    Y=double(rand(41,r)<.3);V=double(rand(13,r)<.3);
    Y(:,1)=1;Y(3,:)=1;Y(:,end)=0;X(6,:)=X(2,:);
    if k==1,Y(1,:)=0;end
    if k==3
        X=sparse(X>0);Q=sparse(Q>0);T=sparse(T>0);
        T(1,:)=0;
    end
    before=rng;
    [p,h]=mlpc_joint_v11(X,Y,Q,V);
    z=mlpc_joint_v11(X,Y,Q,1-V);
    assert(isequal(before,rng));
    assert(isequal(p.model,z.model)&&isequal(p.features,z.features)&&isequal(p.anchor,z.anchor));
    assert(norm(h.scores-mlpc_joint_v11_infer(p,Q),'fro')<1e-10);
    [S,H,q]=mlpc_joint_v11_infer(p,T);
    assert(norm(S(2,:)-mlpc_joint_v11_infer(p,T(2,:)))<1e-10);
    assert(isequal(H,mlpc_decide(S,p.rule)));
    a=p.anchor;b=full(a.codes);cap=floor(a.channels/3);
    assert(isequal(sum(b~=0,2),min(sum(Y,2),cap))&&all(b(:)<=Y(:)));
    ref=mlpc_prox(double(b~=0),zeros(size(b)),.01,p.model.opt);
    assert(norm(b-ref,'fro')<1e-10);
    [A,B,C]=mlpc_joint_v11_cores(p);
    Z=mlpc_joint_v10_map(T,p.features);
    D=full(mlpc_joint_v11_map(T,p)*a.centers');
    W=exp(a.beta*D);W=bsxfun(@rdivide,W,sum(W,2));
    U=bsxfun(@plus,W*B(1:end-1,:),full(B(end,:)));
    raw=mlpc_contract(Z*C,U,r)*A';
    assert(norm(mlpc_joint_v10_offset(p,T,raw)-S,'fro')<1e-10);
    assert(norm(W*b-q.local,'fro')<1e-10);
    if k==3
        assert(norm(q.pooled(1,:)-S(1,:))<1e-10&&S(1,end)==0);
    end
    assert(max(full(sum(B~=0,2)))<=cap&&max(full(sum(C~=0,2)))<=size(C,2)/4);
end
fprintf('PASS V11 anchor transfer, proximal supports, validation isolation and packed TT.\n');
end
