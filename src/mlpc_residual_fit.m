function [p,history]=mlpc_residual_fit(global_fit,X,Y,smooth)
%MLPC_RESIDUAL_FIT Add neighbor-transferable local biases to a shared TT.
% global_fit must be a frozen global-only mlpc_sparse_train fit on X,Y in
% the original row order. No validation or test rows are used here.
% Smooth in [0,1] blends each residual with a leave-self-out local mean.
% This two-stage extension constrains local C to sparse intercept channels.
if nargin<4,smooth=.5;end
p=global_fit;m=p.model;n=m.n;r=m.labels;
if ~strcmp(m.opt.mode,'global')||~isequal(size(Y),[n r])||size(X,1)~=n||...
        ~isreal(Y)||any(Y(:)~=0&Y(:)~=1)||~isscalar(smooth)||~isfinite(smooth)||...
        smooth<0||smooth>1||~isempty(p.prior)||p.map==3||r>59
    error('MLPC:residual','Need a global-only map 1 or 2 fit, 4 to 59 labels and aligned data.');
end
[Z,N]=mlpc_features(X,p.features);
if ~isequal(N,m.neighbors),error('MLPC:order','Use the original training rows in exactly the same order.');end
G=mlpc_sparse_infer(p,X);
E=full(double(Y))-G; E(:,p.unseen)=0;
if smooth>0
    W=leave_out(N,min(20,n-1));
    E=(1-smooth)*E+smooth*(W*E);
end
% Normalize columns of the learned A so the penalty is scale-invariant.
sc=sqrt(sum(m.A.^2,1)); sc(sc<1e-12)=1;
D=bsxfun(@rdivide,m.A,sc);
s=10*ceil((r+1)/10);
% Projected proximal updates of the sample coefficients at fixed A,C.
% The local subproblem is ||E-B*D'||_F^2 + lambda2 * penalty(B).
B=zeros(n,r);step=.5/max(eps,norm(D)^2);budget=floor(s/3);lambda=m.opt.lambda2;
traj=zeros(51,1);traj(1)=sum(E(:).^2);
for i=1:50
    trial=B-2*step*((B*D'-E)*D);
    if budget<r
        [~,idx]=sort(abs(trial),2,'descend');
        trial(bsxfun(@plus,(1:n)',n*(idx(:,budget+1:end)-1)))=0;
    end
    candidate=mlpc_prox(trial,B,step*lambda,m.opt);
    cost=norm(E-candidate*D','fro')^2+lambda*mlpc_penalty(candidate,m.opt);
    if cost>traj(i),traj(i+1)=traj(i);break;end
    B=candidate;traj(i+1)=cost;
    if traj(i)-cost<=1e-7*max(eps,traj(i)),break;end
end
% Collapse the global contraction into the first channel exactly.
assert(~any(m.B(end,2:end)),'Expected one global channel.');
shared=m.C(:,1:r);globalWeight=m.B(end,1);
bias=Z(1,end);
m.C=[sparse(shared),sparse(repmat(m.d,1,r),1:r+1:r*r,1./(sc*full(bias)),m.d,r*(s-1))];
m.B=zeros(n+1,s);m.B(end,1)=globalWeight;m.B(1:n,2:r+1)=B;
m.opt.mode='joint';m.opt.r2=s;p.model=m;
if numel(m.C)<2e6,p.model.C=full(m.C);end
history=struct('objective',traj(1:i+1),'iterations',i,'smooth',smooth);
end

function W=leave_out(N,k)
n=size(N,1);
U=spdiags(1./max(eps,sqrt(full(sum(N.^2,2)))),0,n,n)*N;
index=zeros(n,k);val=index;
for start=1:256:n
    rows=start:min(start+255,n);
    S=full(U(rows,:)*U');
    S(sub2ind(size(S),(1:numel(rows))',rows'))=-inf;
    for j=1:k
        [score,col]=max(S,[],2);index(rows,j)=col;val(rows,j)=max(score,0).^3;
        S(sub2ind(size(S),(1:numel(rows))',col))=-inf;
    end
end
val=bsxfun(@rdivide,val,max(eps,sum(val,2)));
W=sparse(repmat((1:n)',k,1),index(:),val(:),n,n);
end
