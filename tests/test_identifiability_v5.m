function test_identifiability_v5()
%TEST_IDENTIFIABILITY_V5 Verify conditional risks and a null perturbation.
state=rng;
[rows,draws]=identifiability_v5('',35911);
assert(isequal(state,rng) && isequal([rows.panel],[1 2]));
for panel=1:2
    row=rows(panel);
    X=draws(panel).X;
    T=draws(panel).truth;
    [n,d]=size(X);
    sample=bsxfun(@plus,T.B(1:n,:),T.B(end,:));
    edge=find(T.C(1,:)~=0);
    [a,b]=ind2sub([size(T.A,2) size(sample,2)],edge);
    assert(row.active_C==nnz(T.C) && row.active_C==1280);
    assert(row.C_nullity==row.active_C-row.observation_rank);
    assert(row.invisible_map_dim==row.map_rank-row.observation_rank);
    assert(row.invisible_map_dim>0 && row.invisible_map_dim<=row.C_nullity);

    % A null vector of X changes an actual coefficient function while
    % preserving the entire support, X, A, B and noiseless training Y.
    Z=null(X);
    assert(size(Z,2)==1);
    e=find(any(T.A(:,a),1) & any(sample(:,b),1),1);
    C=T.C;
    C(:,edge(e))=C(:,edge(e))+Z;
    assert(isequal(C~=0,T.C~=0));
    signal=@(F,K)mlpc_contract(F*K,sample,size(T.A,2))*T.A';
    assert(norm(signal(X,C)-signal(X,T.C),'fro')<1e-9);
    probe=repmat(Z',n,1);
    assert(norm(signal(probe,C)-signal(probe,T.C),'fro')>1e-6);

    % Independent check using one common label basis and observation
    % space covariance. No per-individual basis or right singular vectors.
    Q=orth(T.A);
    q=size(Q,2);
    U=Q'*T.A(:,a);
    D=sample(:,b);
    M=zeros(n*q,row.active_C);
    F=kron(X,ones(q,1));
    for j=1:numel(edge)
        M(:,(j-1)*d+(1:d))=bsxfun(@times,F,kron(D(:,j),U(:,j)));
    end
    pred=reshape(M*reshape(T.C(:,edge),[],1),q,n)'*Q';
    assert(norm(pred-signal(X,T.C),'fro')<1e-9);
    K=(U'*U).*(D'*D);
    assert(row.map_rank==rank(K)*d);
    G=kron(sparse(K),speye(d));
    P=M*M';
    R=(M*G)*M';
    assert(row.observation_rank==rank(P));
    % Directly condition the Gaussian on noiseless measurements (pinv)
    % and on observations with variance .01. Zero gives an upper bound.
    invP=pinv(P);
    noisy=P+.01*eye(n*q);
    direct=[1-trace(invP*P)/row.active_C,1-trace(noisy\P)/row.active_C,...
            1-trace(invP*R)/trace(G),1-trace(noisy\R)/trace(G)];
    saved=[row.C_clean_mse_fraction,row.C_noisy_mse_fraction,...
           row.probe_clean_mse_fraction,row.probe_noisy_mse_fraction];
    assert(max(abs(direct-saved))<1e-7);
    assert(all(saved>0 & saved<=1) && all(saved([1 3])<=saved([2 4])));
end
fprintf('PASS V5 oracle risks and support-preserving null directions on both panels.\n');
end
