function test_shared_path()
% Verify shared and independent fits, including mixed storage and refits.
state=rng;restore=onCleanup(@()rng(state)); %#ok<NASGU>
rng(192,'twister');
X={randn(64,7),sprand(64,8,.5)};
Q={randn(18,7),sprand(18,8,.5)};
U={randn(13,7),sprand(13,8,.5)};
Y=double(rand(64,4)>.56);V=double(rand(18,4)>.55);
mixed={sparse(Q{1}),full(Q{2})};
[A,sample]=mv_refit_views(X,mixed);
assert(~issparse(A{1}) && issparse(A{2}) && isequal(A{1},[X{1};Q{1}]));
assert(isequal(A{2},[X{2};Q{2}]) && isequal(sample{1},X{1}(1,:)));
for refit=[false true]
    opt=struct('format','all','maxIter',2,'seed',76,'sparseCodes',refit);
    before=rng;
    [p,h]=mvmlpc_train_path(X,Y,Q,V,opt,refit,~refit);
    assert(isequal(rng,before));
    for fmt={'TT','TR','CP'}
        f=fmt{1};opt.format=f;
        [one,log]=mvmlpc_train_path(X,Y,Q,V,opt,refit,~refit);
        assert(isequaln(log,h.(f)) && isequaln(one,p.(f)));
        [s,d]=mvmlpc_infer(one,U);[t,g]=mvmlpc_apply(p.(f),U);
        assert(isequal(s,t) && isequal(d,g));
        if refit
            assert(isfield(log,'sparsification') && isfield(log,'initial_fit'));
            assert(isequal(size(p.(f).F{end},1),1));
        end
    end
end
opt=struct('maxIter',2,'seed',76);
a=mvmlpc_refit(X,Y,Q,V,opt);
b=mvmlpc_refit(X,Y,mixed,V,opt);
assert(isequaln(a.maps,b.maps) && isequaln(a.F,b.F));
p=mvmlpc_train_path(X,Y,mixed,V,opt,true,false);
assert(strcmp(p.maps{1}.kind,'dense') && strcmp(p.maps{2}.kind,'words'));
% All-constant labels give a zero PRESS feature map with a finite scale.
[z,maps]=mv_prepare({randn(7,103)},zeros(7,4),'press');
w=mv_transform({randn(3,103)},maps);
assert(all(isfinite(z{1}(:))) && all(isfinite(w{1}(:))));
disp('PASS shared format selection, frozen outputs, refit storage and zero PRESS maps.');
end
