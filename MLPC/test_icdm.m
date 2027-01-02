function test_icdm()
%TEST_ICDM Verify the single-view equations, transfer and linear pipeline.
addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))),'src'));
state=rng;restore=onCleanup(@()rng(state)); %#ok<NASGU>
rng(401,'twister');
X=randn(72,9);Y=double(X*randn(9,4)>0);
Q=randn(14,9);V=double(rand(14,4)>.5);
before=rng;
o=struct('r1',3,'r2',4,'max_iter',6,'init','random');
for p=1:2
    for q=1:2
        o.p=p;o.q=q;
        [m,h]=mlpc_fit(X,Y,o);
        assert(all(isfinite(h.objective)) && all(diff(h.objective)<=1e-10));
        [theta,raw,reg]=mlpc_selectors(m);
        for key={'A','B','C'}
            k=key{1};pen=reg.(k);
            assert(max(abs(sum(theta.(k).^q,2)-1))<1e-10);
            assert(norm(theta.(k).*raw.(k)-m.(k),'fro')<1e-10);
            assert(abs(diff(pen))<=1e-10*max(1,pen(1)));
        end
    end
end
% One positive nearest neighbor recovers its exact local coefficient.
[~,G]=mlpc_weber_geometry(m);
basis=zeros(size(X,2)*size(Y,2),o.r2);
for j=1:o.r2
    coef=m.C(:,(j-1)*o.r1+(1:o.r1))*m.A';
    basis(:,j)=coef(:);
end
assert(norm(G-basis'*basis,'fro')<1e-9*max(1,norm(G,'fro')));
[S,a]=mlpc_predict(m,X,[],1);
assert(norm(a.Bquery-m.B(1:end-1,:),'fro')<1e-10);
assert(norm(S-a.globalScores-a.local,'fro')<1e-10);
assert(abs(sum(sum((S-Y).^2))-h.loss)<=1e-9*max(1,h.loss));
[~,a]=mlpc_predict(m,Q,zeros(size(Q)));
assert(~any(a.local(:)));
% Validation labels affect thresholds only. Exercise both feature paths.
for sparseInput=[false true]
    R=X;U=Q;
    if sparseInput,R=sparse(R);U=sparse(U);end
    [f,info]=mlpc_pipeline(R,Y,U,V);
    g=mlpc_pipeline(R,Y,U,1-V);
    assert(isequaln(f.model,g.model) && isequaln(f.features,g.features));
    assert(info.fitRows==size(X,1) && info.selectedOn==size(Q,1));
    [S,H]=mlpc_infer(f,U);
    assert(isequal(size(S),size(V)) && all(isfinite(S(:))));
    assert(isequal(H,mlpc_decide(S,f.rule)));
end
% Custom options remain available independently of the linear search.
[f,h,v]=mlpc_train(X,Y,Q,V,struct('max_iter',5,'mode','global'));
[S,H,a]=mlpc_infer(f,Q);
assert(~any(a.local(:)) && h.n_iter<=5 && isequaln(v,mlpc_metrics(V,S,H)));
assert(isequal(before,rng));
disp('PASS single-view MLPC selectors, objective, transfer and calibration.');
end
