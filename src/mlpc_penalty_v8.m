function [pipeline,trace]=mlpc_penalty_v8(X,Y,Q,V,pq,seed,ratios,iters)
%MLPC_PENALTY_V8 Compare Table I penalties at matched initial costs.
%   Only training and validation rows enter this function. No support
%   projection, side predictor, or sample-specific gain is used. Select
%   one joint ESTF fit on validation data using mlpc_calibrate.
%   Use 'ridge' in place of [p q] for the matched quadratic control.
%   [P,H] = mlpc_penalty_v8(X,Y,Xval,Yval,[2 2],17);
%   [S,D] = mlpc_infer(P,Xtest);
if nargin<6,seed=17;end
if nargin<7,ratios=[.001 .01 .1 1];end
if nargin<8,iters=36;end
penalty='exclusive';
if isequal(pq,'ridge'),penalty='ridge';pq=[2 2];end
if ~isnumeric(pq) || numel(pq)~=2 || ~all(ismember(pq(:),[1 2])) || isempty(ratios) || ...
        ~isvector(ratios) || any(~isfinite(ratios(:)) | ratios(:)<=0)
    error('MLPC:comparison','Expected [p q] in {1,2} and positive finite ratios.');
end
Y=full(double(Y));V=full(double(V));
if size(X,1)~=size(Y,1)||size(X,2)~=size(Q,2)||size(Q,1)~=size(V,1)||...
        size(V,2)~=size(Y,2)||isempty(V)||~any(Y(:))||...
        any(Y(:)~=0 & Y(:)~=1)||any(V(:)~=0 & V(:)~=1)
    error('MLPC:comparison','Incompatible input or missing positive training target.');
end
cfg=struct('text',issparse(X),'transform',1,'bias',1);
warm=100;
if cfg.text,cfg.bias=.1;warm=.25;end
[Z,N,state]=mlpc_features(X,cfg);[W,M]=mlpc_features(Q,state);
r=size(Y,2);s=10;
initial=rotated_ridge(Z,Y,s,warm,seed);
opt=struct('r1',r,'r2',s,'seed',seed,'max_iter',iters,'tol',1e-4,...
    'p',pq(1),'q',pq(2),'neighbor_x',N,'penalty',penalty);
% Positive scalars with product one preserve the reconstructed tensor.
% Homogeneity gives equal initial regularizer values in all three cores.
names={'A','B','C'};
R=cellfun(@(k)mlpc_penalty(initial.(k),opt),names);
if any(R<=0 | ~isfinite(R)),error('MLPC:comparison','Degenerate initialization.');end
scale=exp(mean(log(R)));
for j=1:3
    k=names{j}; initial.(k)=initial.(k)*(scale/R(j))^(1/opt.p);
end
opt.initial=initial;
energy=sum(Y(:).^2);
initialLoss=norm(mlpc_contract(Z*initial.C,initial.B(1:end-1,:)+initial.B(end,:),r)*initial.A'-Y,'fro')^2;
best=-Inf;
for j=1:numel(ratios)
    lambda=ratios(j)*energy/(3*scale);
    opt.lambda1=lambda;opt.lambda2=lambda;
    [m,h]=mlpc_fit(Z,Y,opt);
    assert(abs(h.objective(1)-initialLoss-ratios(j)*energy)<=1e-9*max(1,h.objective(1)));
    assert(all(isfinite(h.objective))&&all(diff(h.objective)<=1e-9*max(1,h.objective(1))));
    m.fixedWeber=true;
    S=mlpc_predict(m,W,M,5);
    [rule,v]=mlpc_calibrate(Y,S,V);
    % Exact zero rates and relative effective density. The latter uses
    % (l1/l2)^2 / width within each active group. Empty groups count
    % separately. Neither statistic thresholds small coefficients.
    stats=zeros(3,3);
    for i=1:3
        A=m.(names{i});
        b=max(abs(A),[],2);nz=b>0;A=A(nz,:)./b(nz);
        if any(nz)
            stats(:,i)=[mean(~nz);1-nnz(A)/numel(A);mean(sum(abs(A),2).^2./sum(A.^2,2))/size(A,2)];
        else
            stats(:,i)=[1;NaN;NaN];
        end
    end
    trace(j)=struct('stats',stats,...
        'ratio',ratios(j),'lambda',lambda,'initial_loss',initialLoss,...
        'quality',v,'objective',h.objective,'n_iter',h.n_iter,'loss',h.loss); %#ok<AGROW>
    if v>best
        best=v;
        pipeline=struct('width',size(X,2),'features',state,'model',m,'rule',rule,...
            'validation_score',v,'index',j);
    end
end
end

function t=rotated_ridge(X,Y,s,mu,seed)
% The usual identity/zero warm start can freeze MM coordinates for p*q<4.
% Use an equivalent pair of orthogonal reflections in the latent spaces.
% Preserve all initial effective predictions and local/global separation.
[n,d]=size(X);r=size(Y,2);
if d>n
    F=full(X'*((full(X*X')+mu*eye(n))\Y));
else
    F=(full(X'*X)+mu*eye(d))\(X'*Y);
end
C=zeros(d,r*s);C(:,1:r)=F;
B=zeros(n+1,s);B(end,1)=1;
E=Y-X*F;
[U,~,~]=svd(E'*E);
a=full(mean(X,1))';a=a/max(a'*a,1e-8);
state=rng;restore=onCleanup(@()rng(state)); %#ok<NASGU>
rng(seed,'twister');
for j=2:s
    if j<=r+1,v=U(:,j-1);else,v=randn(r,1)/sqrt(r);end
    C(:,(j-1)*r+(1:r))=a*v';
    B(1:n,j)=.25*(E*v)/max(1,(s-1)/r);
end
f=randn(r,1);g=randn(s,1);
L=eye(r)-2*(f*f')/(f'*f);R=eye(s)-2*(g*g')/(g'*g);
% C*(R kron L) implemented as two matrix multiplies.
C=reshape(reshape(C,d*r,s)*R,d,r*s);
for j=1:s
    cols=(j-1)*r+(1:r);C(:,cols)=C(:,cols)*L;
end
t=struct('A',L,'B',B*R,'C',C);
end
