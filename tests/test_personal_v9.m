function test_personal_v9()
%TEST_PERSONAL_V9 Verify gain, fixed-loop batching, isolation and equivalence.
before=rng;restore=onCleanup(@()rng(before)); %#ok<NASGU>
rng(1906,'twister');
u=zeros(3,4);l=ones(3,4);
assert(mlpc_gain_v9(u,u,u,l)==1 && mlpc_gain_v9(l,l,u,u)==0);
assert(mlpc_gain_v9(u,l/3,u,l)==1.5);
assert(abs(mlpc_gain_v9(u,l/3,u,u)-1/11)<1e-12);
for text=[false true]
    X=randn(44,15);Q=randn(21,15);T=randn(289,15);
    Y=double(rand(44,9)>.65);V=double(rand(21,9)>.5);
    if text,X=sparse(X>.5);Q=sparse(Q>.5);T=sparse(T>.5);T(1,:)=0;end
    for mode={'joint','global','local'}
        opt=struct('mode',mode{1},'max_iter',4,'warm_lambda',10);
        [p,h]=mlpc_personal_v9(X,Y,Q,V,opt);z=mlpc_personal_v8(X,Y,Q,V,opt);
        assert(isequal(z.model,rmfield(p.model,{'personalGain','fastWeber'})));
        assert(h.gain>=0 && h.gain<=1.5 && diff(h.validation_mse)<=1e-13);
        [S,H,a]=mlpc_infer(p,T);
        [Z,N]=mlpc_features(T,p.features);
        [~,b,pool]=mlpc_predict(z.model,Z,N);
        expect=b.globalScores+(pool+h.gain*(b.local-pool));
        assert(norm(S-expect,'fro')<1e-10);
        snap=p;snap.model.C=sparse(p.model.C);
        infer=compile_personal_v9(snap,true);
        [P,F]=infer(T);
        assert(norm(P-S,'fro')<1e-8 && isequal(F,H));
        assert(norm(infer(T(1:12,:))-S(1:12,:),'fro')<1e-8);
        R=size(p.model.A,2);
        check=mlpc_contract(Z*p.model.C,a.Bquery,R)*p.model.A';
        assert(norm(check-a.local,'fro')<1e-10 && isequal(S,a.globalScores+a.local));
        if text||strcmp(mode{1},'global')
            assert(~any(a.Bquery(1,:))&&~any(a.local(1,:))&&~any(pool(1,:)));
        end
        if strcmp(mode{1},'global')
            assert(h.gain==1 && isequal(S,mlpc_infer(z,T)) && isequal(p.rule,z.rule));
        end
        assert(norm(S(1:7,:)-mlpc_infer(p,T(1:7,:)),'fro')<1e-9);
        opt.fastWeber=true;
        [m,h2]=mlpc_personal_v9(X,Y,Q,V,opt);
        [R,D]=mlpc_infer(m,T);
        assert(abs(h2.gain-h.gain)<1e-9 && norm(S-R,'fro')<1e-8 && isequal(H,D));
    end
end
% Full validation statistics must not affect either the learned cores or
% the training-mean fallback.
opt.mode='joint';m=mlpc_personal_v9(X,Y,Q,V,opt);a=mlpc_personal_v9(X,Y,Q,1-V,opt);
assert(isequal(rmfield(m.model,'personalGain'),rmfield(a.model,'personalGain')));
disp('PASS V9 validation gain, component accounting and tiled Weber.');
end
