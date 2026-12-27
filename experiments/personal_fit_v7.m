function [z,h]=personal_fit_v7(X,Y,Q,V,T,opt)
%PERSONAL_FIT_V7 Matched linear ESTF diagnostic. No test labels accepted.
% X, Q and T are raw training, validation and test features respectively.
% Training uses one constrained linear TT with a frozen hyperparameter set.
% Validation alone calibrates decisions. In joint mode the returned scores
% include 20 deterministic permutations, a pooled replacement and a drop.
% Test codes are permuted only for this negative control. There is no
% novelty correction, ancillary prediction head or gain fitting here.
Y=full(double(Y));V=full(double(V));
assert(ismember(opt.mode,{'joint','global','local'}));
cfg=struct('bias',1,'text',issparse(X),'transform',1);
if cfg.text,cfg.bias=.1;end
[Z,N,cfg]=mlpc_features(X,cfg);[val,NV]=mlpc_features(Q,cfg);
[m,h]=mlpc_sparse_fit(Z,Y,N,opt);
assert(all(isfinite(h.objective)) && all(diff(h.objective)<=1e-10*max(1,h.objective(1:end-1))));
m.fixedWeber=true; % Use 64 updates independent of query batch composition.
if ~strcmp(opt.mode,'global')
    [centers,G]=mlpc_weber_geometry(m);
    m.weberCache=struct('centers',centers,'gram',G);
end
vs=mlpc_predict(m,val,NV,5);
[rule,quality]=mlpc_calibrate(Y,vs,V);
[test,NT]=mlpc_features(T,cfg);[S,parts]=mlpc_predict(m,test,NT,5);
cores={m.A,m.B,m.C};
within=1-cellfun(@(a)nnz(a)/max(1,nnz(any(a,2))*size(a,2)),cores);
assert(all(within>=[.75 2/3 .75]-1e-12));
B=parts.Bquery;common=parts.globalScores;
if strcmp(opt.mode,'global')
    assert(~any(any(m.B(1:end-1,:))) && ~any(B(:)) && isequal(S,common));
    variation=0;
else
    if strcmp(opt.mode,'local'),assert(~any(m.B(end,:)) && ~any(common(:)));end
    % ||W_i-Wbar||_F^2 / ||W_i||_F^2, sums over test individuals, where
    % W_i includes the global route. Gram avoids materializing N x D x L.
    energy=@(C)max(0,sum(sum((C*G).*C)));
    variation=sqrt(energy(B-mean(B,1))/max(eps,energy(B+m.B(end,:))));
end
z=struct('mode',opt.mode,'rule',rule,'quality',quality,'within',within,...
    'variation',variation,'local_ratio',norm(parts.local,'fro')/max(eps,norm(S,'fro')),...
    'score',S,'decision',mlpc_decide(S,rule));
if strcmp(opt.mode,'joint')
    R=size(m.A,2);M=full(test*m.C);
    score=@(b)common+mlpc_contract(M,b,R)*m.A';
    assert(norm(S-score(B),'fro')<1e-11*max(1,norm(S,'fro')));
    z.drop=common;
    z.pool=score(repmat(mean(m.B(1:end-1,:),1),size(S,1),1));
    % Preserve every query's features and the entire marginal distribution
    % of effective coefficients, changing only which query gets which code.
    rng0=rng;restore=onCleanup(@()rng(rng0)); %#ok<NASGU>
    rng(130000+opt.seed,'twister');
    z.random=zeros([size(S) 20]);
    for t=1:20
        z.random(:,:,t)=score(B(randperm(size(B,1)),:));
    end
end
end
