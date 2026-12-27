function test_rank_v3()
%TEST_RANK_V3 Verify kernel tiling, held-out isolation and imbalanced priors.
old=rng;restore=onCleanup(@()rng(old)); %#ok<NASGU>
rng(1409,'twister');X=randn(121,11);X(1,:)=0;
Y=double(rand(121,6)>.68);Y(1:90,6)=0;
for cut=[0 7]
    if cut,U=X;else,U=sparse(X>.65);end
    opts=struct('cut',cut,'max_iter',2);
    [p,h,c]=mlpc_rank_train(U(1:90,:),Y(1:90,:),U(91:110,:),Y(91:110,:),{opts,opts});
    assert(c.choice==1 && all(diff(h.objective)<=1e-9));
    [q,g]=mlpc_rank_fit(U(1:90,:),Y(1:90,:),opts);
    assert(isequal(q.model,p.model) && isequal(g.objective,h.objective));
    [S,H,parts]=mlpc_rank_infer(p,U(111:end,:));
    assert(norm(S-(parts.globalScores+parts.local+parts.offset),'fro')<1e-10);
    assert(isequal(H,mlpc_decide(S,p.rule)));
    isolated=mlpc_rank_infer(p,U(113,:));
    assert(norm(isolated-S(3,:))<1e-8,'A query changed with its batch.');
    if cut
        [F,N]=mlpc_rank_map(U(1:90,:),p.features);
        M=p.features;expected=zeros(90);
        for j=1:2
            V=M.centers{j};D=zeros(90);
            for i=1:90,D(i,:)=sum(abs(bsxfun(@minus,V,V(i,:))),2)';end
            expected=expected+M.mix(j)*exp(-M.gamma(j)*D/M.band(j));
        end
        assert(norm(F(:,1:90)*M.R-expected,'fro')<1e-9);
        assert(norm(N-p.model.neighbors,'fro')<1e-10);
    else
        assert(all(S(:,6)>=-1e-12 & S(:,6)<=1/92));
        assert(isequal(p.count,sum(Y(1:90,:),1)));
        assert(all(isfinite(p.adjust)) && p.adjust(6)==0);
    end
    opts.mode='global';q=mlpc_rank_fit(U(1:90,:),Y(1:90,:),opts);
    [~,~,parts]=mlpc_rank_infer(q,U(111:end,:));
    assert(nnz(parts.local)==0);
end
fprintf('PASS rank V3: kernel tiles, training isolation, sparse novelty and controls.\n');
end
