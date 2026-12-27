function test_local_v4()
%TEST_LOCAL_V4 Check the fitted transfer, zero gain and validation isolation.
old=rng;restore=onCleanup(@()rng(old)); %#ok<NASGU>
rng(1729,'twister');
ix=mod((0:71)',4)+1;X=zeros(72,8);
X(sub2ind(size(X),(1:72)',ix))=1;
X(:,5:8)=.02*rand(72,4);
Y=double(X(:,1:4)>0);
for kind=1:3
    F=X;L=[Y zeros(72,2)];
    if kind==2,L(1,:)=0;end
    if kind==3,F=sparse(F);end
    A=F(1:48,:);R=L(1:48,:);Q=F(49:60,:);V=L(49:60,:);T=F(61:end,:);
    opt=struct('mode','global','map',1+(kind==2),'cold',kind==3,'max_iter',2);
    anchor=mlpc_sparse_train(A,R,Q,V,opt);
    % A deliberately weak anchor makes all three branches exercise a
    % positive local gain independently of optimization platform.
    anchor.model.C(:)=0;
    anchor.rule.threshold(:)=.1;
    state=rng;
    [p,h]=mlpc_local_v4(anchor,A,R,Q,V);
    [q,g]=mlpc_local_v4(anchor,A,R,Q,1-V);
    assert(isequal(state,rng)&&isequal(h.fit,g.fit)&&isequal(h.scores,g.scores));
    assert(all(diff(h.fit.objective)<=1e-11));
    assert(h.choice>1 && p.local_gain>0 && q.local_gain==0);
    assert(h.log(h.choice,3)>=max(h.log(:,3))-1e-12);
    assert(isequal(p.rule,anchor.rule));
    assert(norm(mlpc_local_v4_infer(p,Q)-h.scores(:,:,h.choice),'fro')<1e-11);
    m=p.model;
    assert(all(sum(m.B~=0,2)*3<=size(m.B,2)));
    assert(all(sum(m.C~=0,2)*4<=size(m.C,2)));
    assert(nnz(m.A)*4<=size(m.A,2)*nnz(any(m.A,2)));
    G=mlpc_sparse_infer(anchor,T);
    assert(isequal(G,mlpc_local_v4_infer(q,T)));
    [S,H,parts]=mlpc_local_v4_infer(p,T);
    assert(norm(S-G-parts.local,'fro')<1e-10);
    assert(norm(parts.local-parts.sharedAdjustment-parts.personal,'fro')<1e-10);
    assert(nnz(parts.personal)>0);
    assert(norm(parts.globalScores+parts.offset-G,'fro')<1e-10);
    assert(isequal(H,mlpc_decide(S,p.rule)) && nnz(parts.local)>0);
    assert(norm(mlpc_local_v4_infer(p,T(1,:))-S(1,:))<1e-7);
    assert(isequal(S(:,p.unseen),G(:,p.unseen)));
    % Invalid training order must not be silently paired with old features.
    bad=false;
    try
        mlpc_local_v4(anchor,flipud(A),flipud(R),Q,V);
    catch err
        bad=strcmp(err.identifier,'MLPC:order');
    end
    assert(bad);
end
disp('PASS personalized TT: selection, validation isolation, order, sparsity, cold labels and batch scoring.');
end
