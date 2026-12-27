function [m,h]=mlpc_fit(X,Y,opt)
%MLPC_FIT Fit exclusive sparse tensor train regression, ICDM 2023.
%   [M,H] = mlpc_fit(X,Y,OPT), X N-by-D, Y N-by-L. No implicit centering
%   or intercept. Use 0/1 for classification. Real responses also work.
%   Rows of A,B,C store label, sample and feature groups, respectively.
%   The last row of B stores the global component. The learned cores are
%   the effective (tilde) variables of Eq. 14. See mlpc_selectors.
%   OPT.mode = 'joint' | 'global' | 'local'. OPT.penalty = 'exclusive'
%   or 'ridge'. OPT.p and OPT.q select a regularizer from Table I.
if nargin<3, opt=struct(); end
ticFit=tic;
X=double(X); Y=full(double(Y)); [n,d]=size(X); l=size(Y,2);
if ~ismatrix(X)||~ismatrix(Y)||~isreal(X)||~isreal(Y)||n~=size(Y,1)||...
        min([n,d,l])<1||any(~isfinite(nonzeros(X)))||any(~isfinite(Y(:)))
    error('MLPC:input','Expected finite real matrices with matching nonempty rows.');
end
o=struct('fastProx',false,'r1',l,'r2',10,'lambda1',1e-3,'lambda2',1e-3,'p',2,'q',2,...
    'penalty','exclusive','mode','joint','init','ridge','warm_lambda',1,...
    'local_scale',0.25,'seed',17,'max_iter',1000,'tol',1e-4,'balance',true,...
    'neighbor_x',[],'initial',[]);
names=fieldnames(opt);
for i=1:numel(names)
    k=names{i};
    if ~isfield(o,k), error('MLPC:option','Unknown option %s',k); end
    o.(k)=opt.(k);
end
r=o.r1; s=o.r2;
ints=[r,s,o.max_iter]; pars=[o.lambda1,o.lambda2,o.warm_lambda,o.local_scale,o.tol];
if ~all(isfinite([ints pars]))||any(ints<1)||any(ints~=round(ints))||r>l||...
        any(pars<0)||o.warm_lambda<=0||~ismember(o.p,[1,2])||~ismember(o.q,[1,2])||...
        ~any(strcmp(o.penalty,{'exclusive','ridge'}))||~any(strcmp(o.init,{'random','ridge'}))||...
        ~any(strcmp(o.mode,{'joint','global','local'}))
    error('MLPC:option','Invalid ranks, iteration controls, mode or regularization.');
end
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
rng(o.seed,'twister');
if isempty(o.neighbor_x), NX=X; else, NX=double(o.neighbor_x); end
if size(NX,1)~=n||~isreal(NX)||any(~isfinite(nonzeros(NX)))
    error('MLPC:neighbors','Invalid training neighbor features.');
end
o.neighbor_x=[];
[A,B,C]=initialize(X,Y,o);
o.initial=[];
local=~strcmp(o.mode,'global'); globalOn=~strcmp(o.mode,'local');
if ~local, B(1:n,:)=0; end
if ~globalOn, B(end,:)=0; end
% The diagonal change of variable sqrt(N)*B(end,:) equalizes curvature.
w=[ones(n,1);1/n];
T=full(X*C); D=bsxfun(@plus,B(1:n,:),B(end,:));
H=mlpc_contract(T,D,r); E=H*A'-Y;
la=o.lambda2; lc=o.lambda1;
R=[la*mlpc_penalty(A,o),la*mlpc_penalty(B,o),lc*mlpc_penalty(C,o)];
loss=sum(E(:).^2);
obj=zeros(o.max_iter+1,1); obj(1)=loss+sum(R);
if ~isfinite(obj(1)), error('MLPC:numeric','Nonfinite initial objective.'); end
steps=[0 0 0]; nback=0; status='max_iter';
for iter=1:o.max_iter
    for b=1:3
        if b==1
            Z=A; g=2*(E'*H); lambda=la;
        elseif b==2
            Z=B; lambda=la; U=E*A;
            g0=2*reshape(sum(bsxfun(@times,reshape(T,n,r,s),U),2),n,s);
            g=[local*g0;globalOn*sum(g0,1)];
        else
            Z=C; lambda=lc;
            g=2*full(X'*reshape(bsxfun(@times,E*A,reshape(D,n,1,s)),n,r*s));
        end
        if b==2, P=bsxfun(@times,g,w); else, P=g; end
        if steps(b)==0
            % Initial directional curvature avoids a costly spectral bound.
            if b==1
                Q=H*P';
            elseif b==2
                Q=mlpc_contract(T,bsxfun(@plus,P(1:n,:),P(end,:)),r)*A';
            else
                Q=mlpc_contract(X*P,D,r)*A';
            end
            t=sum(g(:).*P(:))/max(2*sum(Q(:).^2),eps);
            if t<=0, t=1; end
        else
            t=steps(b);
        end
        t=min(1e8,t);
        accepted=false;
        for bt=0:40
            if b==2
                Z1=mlpc_prox(Z-t*P,Z,t*lambda*w,o);
                D1=bsxfun(@plus,Z1(1:n,:),Z1(end,:));
                H1=mlpc_contract(T,D1,r); E1=H1*A'-Y;
            elseif b==1
                Z1=mlpc_prox(Z-t*P,Z,t*lambda,o);
                E1=H*Z1'-Y;
            else
                Z1=mlpc_prox(Z-t*P,Z,t*lambda,o);
                T1=full(X*Z1); H1=mlpc_contract(T1,D,r); E1=H1*A'-Y;
            end
            R1=lambda*mlpc_penalty(Z1,o); loss1=sum(E1(:).^2);
            if isfinite(loss1+R1) && loss1+R1<=loss+R(b)
                accepted=true; break;
            end
            t=t/2;
        end
        nback=nback+bt;
        if ~accepted, steps(b)=0; continue; end
        diffZ=Z1-Z;
        if b==2
            sq=sum(sum(diffZ.^2,2)./w);
        else
            sq=sum(diffZ(:).^2);
        end
        curvature=2*sum((E1(:)-E(:)).^2);
        steps(b)=min(1.5*t,max(.5*t,sq/max(curvature,realmin)));
        loss=loss1; E=E1; R(b)=R1;
        if b==1, A=Z1;
        elseif b==2, B=Z1; D=D1; H=H1;
        else, C=Z1; T=T1; H=H1;
        end
    end
    % Balance homogeneous penalties. The product of the scales equals one.
    if o.balance && all(R>1e-28)
        degree=o.p; if strcmp(o.penalty,'ridge'), degree=2; end
        f=exp((mean(log(R))-log(R))/degree);
        A=A*f(1); B=B*f(2); C=C*f(3);
        R=R.*f.^degree; steps=steps.*f.^2;
        T=T*f(3); D=D*f(2); H=H/f(1);
    end
    obj(iter+1)=loss+sum(R);
    if abs(obj(iter)-obj(iter+1))<=o.tol*max(eps,obj(iter))
        status='relative_change'; break
    end
end
h=struct('objective',obj(1:iter+1),'n_iter',iter,'status',status,'loss',loss,...
    'regularizers',R,'backtracks',nback,'seconds',toc(ticFit));
m=struct('A',A,'B',B,'C',C,'opt',o,'neighbors',NX,'n',n,'d',d,'labels',l);
end

function [A,B,C]=initialize(X,Y,o)
[n,d]=size(X); l=size(Y,2); r=o.r1; s=o.r2;
if ~isempty(o.initial)
    A=o.initial.A; B=o.initial.B; C=o.initial.C;
    if ~isequal(size(A),[l r])||~isequal(size(B),[n+1 s])||~isequal(size(C),[d r*s])
        error('MLPC:init','Incompatible warm start.');
    end
    return
end
if strcmp(o.init,'random')
    A=randn(l,r)/sqrt(r); B=randn(n+1,s)/sqrt(s);
    C=randn(d,r*s)*max(1e-4,norm(Y,'fro')/sqrt(numel(Y)))/max(1,norm(X,'fro')/sqrt(n));
    return
end
if r==l, A=eye(l); else, [u,~,~]=svd(Y'*Y); A=u(:,1:r); end
V=Y*A;
if d>n
    core=full(X'*((full(X*X')+o.warm_lambda*eye(n))\V));
else
    core=(full(X'*X)+o.warm_lambda*eye(d))\(X'*V);
end
C=zeros(d,r*s); C(:,1:r)=core;
B=zeros(n+1,s);
if strcmp(o.mode,'local'), B(1:n,1)=1; else, B(end,1)=1; end
if s>1 && ~strcmp(o.mode,'global')
    % Seed distinct local channels with residual directions from fit rows.
    % The mean feature vector is normalized to unit average response.
    residual=V-X*core;
    [U,~,~]=svd(residual'*residual);
    a=full(mean(X,1))'; a=a/max(a'*a,1e-8);
    if norm(a)<eps, a=randn(d,1)/sqrt(d); end
    for j=2:s
        if j<=r+1, v=U(:,j-1); else, v=randn(r,1)/sqrt(r); end
        C(:,(j-1)*r+(1:r))=a*v';
        B(1:n,j)=o.local_scale*(residual*v)/max(1,(s-1)/r);
    end
end
end
