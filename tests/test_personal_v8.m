function test_personal_v8()
%TEST_PERSONAL_V8 Reconstruct both TT losses, with explicit per-sample maps.
before=rng; restore=onCleanup(@()rng(before)); %#ok<NASGU>
rng(821,'twister');
tiny=[1 0;1 0;0 0;0 1;-1 0];
P=mlpc_transfer_graph(tiny,50);
assert(isequal(full(P),double([0 1 0 0 0;1 0 0 0 0;zeros(3,5)])));
for asText=[false true]
    X=randn(41,12);Q=randn(8,12);
    Y=double(rand(41,8)>.7);V=double(rand(8,8)>.6);
    if asText,X=sparse(X>.85);Q=sparse(Q>.85);end
    X(2,:)=X(1,:);X(3,:)=0;
    for mode={'joint','global','local'}
        for w=[0 .35 1]
            o=struct('mode',mode{1},'max_iter',6,'transfer',w,'warm_lambda',2);
            [p,h]=mlpc_personal_v8(X,Y,Q,V,o);m=p.model;
            [Z,N]=mlpc_features(X,p.features);P=mlpc_transfer_graph(N);
            assert(~nnz(diag(P))&&all(sum(P~=0,2)<=5)&&all(nonzeros(P)>0));
            assert(all(abs(sum(P,2)-any(P,2))<1e-10));
            % Explicitly form each L x D map without using mlpc_contract.
            r=size(m.A,2);s=size(m.B,2);U=zeros(size(Z,2)*r,s);
            for j=1:s
                W=m.C(:,(j-1)*r+(1:r))*m.A';
                U(:,j)=W(:);
            end
            B=m.B(1:end-1,:); C=m.B(end,:);
            a=loss(Z,Y,U,B+C);b=loss(Z,Y,U,P*B+C);
            v=(1-w)*a+w*b;
            reg=m.opt.lambda1*mlpc_penalty(m.C,m.opt)+...
                m.opt.lambda2*(mlpc_penalty(m.A,m.opt)+mlpc_penalty(m.B,m.opt));
            assert(abs(v-h.loss)<1e-9*max(1,v));
            assert(abs(v+reg-h.objective(end))<1e-9*max(1,v+reg));
            assert(all(diff(h.objective)<=1e-10)&&all(h.accepted>0));
            if strcmp(mode{1},'global')
                if w==0,base=m;end
                assert(isequal(m.B,base.B)&&isequal(m.A,base.A)&&isequal(m.C,base.C));
            end
            if w==.35
                q=mlpc_personal_v8(X,Y,Q,1-V,o);
                assert(isequal(p.model,q.model));
                [S,D]=mlpc_infer(p,Q);
                z=personal_fit_v7(X,Y,Q,V,Q,o);
                assert(isequal(S,z.score)&&isequal(D,z.decision));
                assert(norm(S(1,:)-mlpc_infer(p,Q(1,:)))<1e-10);
            end
        end
    end
end
o.transfer=single(.35);
p=mlpc_personal_v8(X,Y,Q,V,o);assert(isa(p.model.opt.transfer,'double'));
bad=full(double(X));bad(1)=Inf;ok=false;
try
    mlpc_personal_v8(bad,Y,Q,V,o);
catch err
    ok=strcmp(err.identifier,'MLPC:features');
end
assert(ok);
for x={NaN,-.5,1.01,[],[0 1]}
    o.transfer=x{1}; ok=false;
    try
        mlpc_personal_v8(X,Y,Q,V,o);
    catch err
        ok=strcmp(err.identifier,'MLPC:transfer');
    end
    assert(ok);
end
disp('PASS V8 graph exclusion, explicit TT losses, transfer endpoints and validation isolation.');
end

function v=loss(X,Y,U,D)
v=0;
for i=1:size(Y,1)
    W=reshape(U*D(i,:)',size(X,2),size(Y,2));
    v=v+sum((X(i,:)*W-Y(i,:)).^2);
end
end
