function test_multiview_v10()
%TEST_MULTIVIEW_V10 Compare to the original solver across ranks and views.
test_mvmlpc
state=rng;restore=onCleanup(@()rng(state)); %#ok<NASGU>
rng(1285,'twister');
for dims={[1 2],[5 2 1],[4 3 5 4],[5 4 2 3 2]}
    r=dims{1};V=numel(r)-1;
    X=cell(1,V);Q=cell(1,V);
    for v=1:V
        X{v}=randn(40,6+v);Q{v}=randn(63,6+v);
        if mod(v,2)==0,X{v}=sparse(X{v});Q{v}=sparse(Q{v});end
        X{v}(2,:)=X{v}(1,:);Q{v}(1,:)=0;Q{v}(2,:)=X{v}(1,:);
    end
    Y=double(rand(40,6)>.6);
    for k=[1 5 12]
        o=struct('rank',r,'maxIter',9,'k',k,'cache',false,'lambda1',.05,'lambda2',.01);
        [p,h]=mvmlpc_fit(X,Y,o);o.cache=true;[m,z]=mvmlpc_fit(X,Y,o);
        assert(isequal(p.cores,m.cores)&&isequal(h,z));
        [a,b]=mvmlpc_predict(p,Q);[c,d]=mvmlpc_predict(m,Q);
        assert(isequal(b.neighbors,d.neighbors)&&max(abs(b.weights(:)-d.weights(:)))<1e-12);
        assert(max(abs(a(:)-c(:)))<1e-8 && norm(d.coefficients(1,:))==0);
        assert(norm(c-d.localScores-d.globalScores,'fro')<1e-10);
        one=cellfun(@(x)x(5,:),Q,'UniformOutput',false);
        assert(norm(mvmlpc_predict(m,one)-c(5,:))<1e-9);
        % Identical sites and singular Gram metrics are valid.
        p.metric(:)=0;m.metric(:)=0;
        assert(norm(mvmlpc_predict(p,Q)-mvmlpc_predict(m,Q),'fro')<1e-10);
    end
end
X={ [randn(32,7),ones(32,1)], [randn(32,4),ones(32,1)] };
Y=double(rand(32,6)>.6);
[F,r,W]=mvmlpc_ridge_start(X,Y,4,.5);
globalMap=F;globalMap{end}(1:end-1,:)=0;
score=[X{1}(:,1:end-1),X{2}]*W;
assert(abs(mvmlpc_loss(X,Y,globalMap,r)-norm(score-Y,'fro')^2)<1e-10);
o=struct('rank',r,'initial',{F},'maxIter',3);
[m,h]=mvmlpc_fit(X,Y,o);
assert(isempty(m.options.initial)&&all(diff(h.objective)<=1e-10));
o.initial{2}(1)=NaN;
caught=false;try,mvmlpc_fit(X,Y,o);catch err,caught=strcmp(err.identifier,'MVMLPC:initial');end
assert(caught);
disp('PASS V10 multiview sweep cache, scalar reference and independent stopping.');
end
