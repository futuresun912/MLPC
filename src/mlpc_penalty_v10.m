function [p,h,lean,anchor]=mlpc_penalty_v10(X,Y,Q,V,arm,seed,ratios)
%MLPC_PENALTY_V10 Unmasked joint ESTF along a matched regularization grid.
% [p,h,lean]=mlpc_penalty_v10(Xtrain,Ytrain,Xval,Yval,'p22',17)
% arm is p22, p21, p12, p11 or ridge. p is selected on validation utility.
% lean is a second readout of the same candidates. It first requires all
% groups and the exact A/B/C sparsity targets, then maximizes utility. If
% no candidate is feasible, lean.feasible is false and lean equals p.
% anchor is the last candidate, the V9 reference cost by default.
% To log training-only sparsity, pass [] for both validation inputs. This
% omits calibration and returns empty pipelines, with h as the sole result.
if nargin<6,seed=17;end
if nargin<7,ratios=[.001 .03 .3 1];end
names={'p22','p21','p12','p11','ridge'};pq=[2 2;2 1;1 2;1 1;2 2];
if ~ischar(arm)||~any(strcmp(arm,names))||~isnumeric(ratios)||~isreal(ratios)||...
        ~isvector(ratios)||isempty(ratios)||any(~isfinite(ratios(:))|ratios(:)<=0)
    error('MLPC:penaltyV10','Expected a named penalty and positive finite cost ratios.');
end
Y=full(double(Y));V=full(double(V));
trainingOnly=isequal(size(Q),[0 0])&&isequal(size(V),[0 0]);
badValidation=size(X,2)~=size(Q,2)||size(Q,1)~=size(V,1)||size(V,2)~=size(Y,2)||isempty(V);
if size(X,1)~=size(Y,1)||(~trainingOnly&&badValidation)||~any(Y(:))||...
        any(Y(:)~=0 & Y(:)~=1)||any(V(:)~=0 & V(:)~=1)
    error('MLPC:penaltyV10','Expected aligned training and validation data with binary targets.');
end
% V9 scaling, ridge strength, ranks and iteration budgets on Table IV data.
cfg=struct('text',issparse(X),'transform',1,'bias',.1);
if cfg.text
    [Z,N,state]=mlpc_features(X,cfg);s=6;mu=.25;cap=7;
else
    [~,~,state]=mlpc_features(X,cfg);state.scale=10*state.scale;
    [Z,N]=mlpc_features(X,state);s=10;mu=2.5;cap=35;
end
if ~trainingOnly,[W,M]=mlpc_features(Q,state);end
r=size(Y,2);k=find(strcmp(arm,names));penalty='exclusive';if k==5,penalty='ridge';end
o=struct('r1',r,'r2',s,'seed',seed,'max_iter',cap,'tol',1e-4,'p',pq(k,1),'q',pq(k,2),...
    'neighbor_x',N,'penalty',penalty,'warm_lambda',mu);
[t,residual]=warm(Z,Y,s,mu,seed);
cores={'A','B','C'};
cost=cellfun(@(c)mlpc_penalty(t.(c),o),cores);
if any(~isfinite(cost)|cost<=0),error('MLPC:penaltyV10','Degenerate warm start.');end
% Use the V9 starting regularization schedule to specify the reference
% costs. All five arms match those costs separately in EACH core.
base=[1.5,1.5,1.5];
if cfg.text,base=[.5,.5,.5];elseif r<=8,base=[6,6,.1];end
ref=struct('p',2,'q',2,'penalty','exclusive');
target=base.*cellfun(@(c)mlpc_penalty(t.(c),ref),cores);
unit=exp(mean(log(target./cost)));
for j=1:3
    c=cores{j}; t.(c)=t.(c)*(target(j)/(unit*cost(j)))^(1/o.p);
end
initialCost=unit*cellfun(@(c)mlpc_penalty(t.(c),o),cores);
assert(all(abs(initialCost-target)<=1e-9*max(1,target)));
zeroStart=cellfun(@(c)1-nnz(t.(c))/numel(t.(c)),cores);
o.initial=t;
energy=sum(target);
p=[];lean=[];anchor=[];best=-Inf;sparseBest=-Inf;
for j=1:numel(ratios)
    lambda=ratios(j)*unit;
    o.lambda1=lambda;o.lambda2=lambda;
    [m,a]=mlpc_fit(Z,Y,o);
    assert(abs(a.objective(1)-residual-ratios(j)*energy)<=1e-8*max(1,a.objective(1)));
    assert(all(isfinite(a.objective))&&all(diff(a.objective)<=1e-9*max(1,a.objective(1))));
    m.fixedWeber=true;
    if trainingOnly
        S=[];rule=[];quality=NaN;
    else
        S=mlpc_predict(m,W,M,5);
        [rule,quality]=mlpc_calibrate(Y,S,V);
    end
    occ=cellfun(@(c)sum(m.(c)~=0,2),cores,'UniformOutput',false);
    empty=cellfun(@(v)nnz(v==0),occ);
    z=1-cellfun(@sum,occ)./max(1,cellfun(@nnz,occ).*[r s r*s]);
    z(cellfun(@nnz,occ)==0)=0;
    ok=all(empty==0)&&all(z>=[.75 2/3 .75]-1e-12);
    h(j)=struct('start_zero',zeroStart,'reference',initialCost,'ratio',ratios(j),'lambda',lambda,'initial_loss',residual,'objective',a.objective,...
        'loss',a.loss,'steps',a.n_iter,'quality',quality,'occ',{occ},'empty',empty,'z',z,...
        'feasible',ok,'rule',rule,'validation',S); %#ok<AGROW>
    if trainingOnly,continue;end
    if quality>best || (ok && quality>sparseBest) || j==numel(ratios)
        q=struct('width',size(X,2),'features',state,'model',m,'rule',rule,...
            'validation_score',quality,'index',j,'feasible',ok);
        if j==numel(ratios),anchor=q;end
        if quality>best,p=q;best=quality;end
        if ok && quality>sparseBest,lean=q;sparseBest=quality;end
    end
end
if sparseBest==-Inf,lean=p;end
end

function [t,loss]=warm(X,Y,s,mu,seed)
[n,d]=size(X);r=size(Y,2);
if d>n
    C=full(X'*((full(X*X')+mu*eye(n))\Y));
else
    C=(full(X'*X)+mu*eye(d))\(X'*Y);
end
B=zeros(n+1,s);B(end,1)=1;E=Y-X*C;
[U,~,~]=svd(E'*E);
a=full(mean(X,1))';a=a/max(a'*a,1e-8);
previous=rng;restore=onCleanup(@()rng(previous)); %#ok<NASGU>
rng(seed,'twister');
if norm(a)<eps,a=randn(d,1)/sqrt(d);end
C=[C,zeros(d,r*(s-1))];
for j=2:s
    if j<=r+1,v=U(:,j-1);else,v=randn(r,1)/sqrt(r);end
    C(:,(j-1)*r+(1:r))=a*v';
    B(1:n,j)=.25*(E*v)/max(1,(s-1)/r);
end
loss=norm(mlpc_contract(X*C,B(1:n,:)+B(end,:),r)-Y,'fro')^2;
% Rotate both bonds to avoid locking exact zeros of identity initialization
% in fixed-selector majorization. The same draws serve every arm and cost.
L=rotate(r);R=rotate(s);
C=reshape(reshape(C,d*r,s)*R,d,r*s);
for j=1:s
    idx=(j-1)*r+(1:r);C(:,idx)=C(:,idx)*L;
end
t=struct('A',L,'B',B*R,'C',C);
end

function U=rotate(r)
A=randn(r);
K=.0005*(A-A')/sqrt(2*r);
U=(eye(r)-K)\(eye(r)+K);
end
