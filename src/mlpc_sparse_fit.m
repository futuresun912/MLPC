function [model,h]=mlpc_sparse_fit(X,Y,N,opt)
%MLPC_SPARSE_FIT Projected ESTF (default p=q=2) with explicit support bounds.
% X must end with a constant, nonzero intercept. N holds search features.
% This variant preserves the TT scores and Eq.14 objective but restricts
% its feasible set. Each ordinary feature shares a global and one learned
% local channel. The intercept and label core have separate entry budgets.
% The effective sample rows (including global) have <=floor(r2/3) entries.
% opt.transfer in [0,1] mixes the in-sample loss with a leave-self-out
% coefficient interpolation loss. Only training coordinates N are used.
% This optional extension leaves inference and all support bounds intact.
if nargin<4, opt=struct(); end
timer=tic; X=double(X); Y=full(double(Y)); [n,d]=size(X); r=size(Y,2);
if n<2||r<4||d<2||n~=size(Y,1)||size(N,1)~=n||any(X(:,end)~=X(1,end))||X(1,end)==0||...
    ~isreal(X)||~isreal(N)||~isreal(Y)||any(~isfinite(nonzeros(X)))||any(~isfinite(Y(:)))||any(~isfinite(nonzeros(N)))
    error('MLPC:sparseFit','Need aligned finite matrices, >=4 labels and a nonzero bias column.');
end
o=struct('fastProx',false,'r2',10,'warm_lambda',1,'lambda1',.01,'lambda2',.01,'max_iter',30,...
    'tol',1e-4,'seed',17,'local_scale',.25,'init_global',[],'penalty','exclusive','mode','joint','p',2,'q',2,'transfer',0);
keys=fieldnames(opt);
for k=1:numel(keys)
    key=keys{k};
    if ~isfield(o,key),error('MLPC:sparseFit','Unknown option %s',key);end
    o.(key)=opt.(key);
end
s=o.r2; args=[s o.max_iter o.warm_lambda o.lambda1 o.lambda2 o.tol o.local_scale];
if numel(args)~=7||any(~isfinite(args))||any(args<0)||s<9||s~=floor(s)||o.max_iter<1||...
        o.max_iter~=floor(o.max_iter)||o.warm_lambda<=0||~any(strcmp(o.penalty,{'exclusive','ridge'}))||~any(strcmp(o.mode,{'joint','global','local'}))
    error('MLPC:sparseFit','Invalid sparse configuration.');
end
if ~isscalar(o.p)||~isscalar(o.q)||~ismember(o.p,[1 2])||~ismember(o.q,[1 2])
    error('MLPC:sparseFit','Both penalty indices must be 1 or 2.');
end
degree=o.p;if strcmp(o.penalty,'ridge'),degree=2;end
o.r1=r;
if ~isnumeric(o.transfer)||~isscalar(o.transfer)||~isreal(o.transfer)||~isfinite(o.transfer)||o.transfer<0||o.transfer>1
    error('MLPC:transfer','Expected a mixing weight in [0,1].');
end
o.transfer=double(o.transfer);
hasLocal=~strcmp(o.mode,'global');hasGlobal=~strcmp(o.mode,'local');
old=rng; restore=onCleanup(@()rng(old)); %#ok<NASGU>
rng(o.seed,'twister');
if ~isempty(o.init_global)
    W=full(o.init_global);
    assert(isequal(size(W),[d r])&&all(isfinite(W(:))));
elseif d>n
    W=full(X'*((full(X*X')+o.warm_lambda*eye(n))\Y));
else
    W=(full(X'*X)+o.warm_lambda*eye(d))\(X'*Y);
end
o.init_global=[];
A=eye(r); E0=Y-X*W; [V,~,~]=svd(E0'*E0);
if s-1>r, V=[V randn(r,s-1-r)/sqrt(r)]; end
V=V(:,1:s-1);
Z=X(:,1:d-1); bias=full(X(1,end));
% Route a feature to the local residual direction with the largest
% normalized correlation. All features participate in the global path.
R=E0*V; t=bsxfun(@rdivide,R,max(sqrt(sum(R.^2,1)),1e-12));
[~,route]=max(abs(Z'*t),[],2);
inds=cell(s-1,1); blocks=cell(s-1,1);
for j=1:s-1
    inds{j}=find(route==j); blocks{j}=Z(:,inds{j});
end
B=[zeros(n,1),o.local_scale*R;1 zeros(1,s-1)];
if ~hasLocal,B(1:n,:)=0;end
if ~hasGlobal,B(end,:)=0;B(1:n,1)=1;end
B=keep_rows(B,floor(s/3)); aCap=floor(numel(A)*.25); fCap=floor(r*s*.25);
C=[W(1:end-1,:),zeros(d-1,r)];
u=[W(end,:),reshape(V,1,[])/bias];
u(r+1:end)=keep_rows(u(r+1:end),fCap-r);
if ~hasLocal,u(r+1:end)=0;end
clear W E0 R t V
% D = lift * B stacks two designs on the SAME sample core. Their
% square-root weights also scale Y. The common row is added exactly once
% even on isolated rows. For global-only fits the loss is unchanged.
lift=[]; nobs=n;
if o.transfer>0 && hasLocal
    P=mlpc_transfer_graph(N,5);
    a=sqrt(1-o.transfer); b=sqrt(o.transfer); one=sparse(ones(n,1));
    lift=[a*speye(n) a*one;b*P b*one];
    Y=[a*Y;b*Y]; nobs=2*n;
end
[T,H]=forward(C,u,B,Z,blocks,inds,bias,lift);
E=H*A'-Y; loss=sum(E(:).^2);
la=o.lambda2; lc=o.lambda1;
cost=@(M)mlpc_penalty(M,o);
reg=[la*cost(A),la*cost(B),lc*(cost(C)+cost(u))];
obj=zeros(o.max_iter+1,1);obj(1)=loss+sum(reg);
steps=zeros(1,3); status='max_iter'; btCount=0;acceptedCount=zeros(1,3);
w=[ones(n,1);1/n];
for it=1:o.max_iter
    for b=1:3
        if b==1
            g=2*(E'*H);g2=0;
        elseif b==2
            U=2*E*A; g0=zeros(nobs,s);
            for j=1:s, g0(:,j)=sum(T{j}.*U,2); end
            if isempty(lift)
                g=[hasLocal*g0;hasGlobal*mean(g0,1)];
            else
                g=lift'*g0;
                g(end,:)=hasGlobal*g(end,:)/n;
            end
            g2=0;
        else
            U=2*E*A;
            g=zeros(d-1,2*r); g2=zeros(1,r*s);
            if ~isempty(lift),D=lift*B;end
            for j=1:s
                J=(j-1)*r+(1:r);
                if isempty(lift)
                    Q=bsxfun(@times,U,B(1:n,j)+B(end,j));
                else
                    Q=bsxfun(@times,U,D(:,j));
                    Q=Q(1:n,:)+Q(n+1:end,:);
                end
                g2(J)=bias*sum(Q,1);
                if j==1
                    g(:,1:r)=Z'*Q;
                else
                    g(inds{j-1},r+1:end)=blocks{j-1}'*Q;
                end
            end
        end
        t=steps(b);
        if t<=0
            if b==1
                delta=H*g'; mag=sum(g(:).^2);
            elseif b==2
                delta=combine(T,g,lift)*A';mag=sum(sum(g.^2,2)./w);
            else
                [~,dh]=forward(g,g2,B,Z,blocks,inds,bias,lift);delta=dh*A';mag=sum(g(:).^2)+sum(g2(:).^2);
            end
            t=min(1e3,max(1e-12,mag/max(eps,2*sum(delta(:).^2))));
        end
        ok=false;
        for bt=0:26
            if b==1
                A1=cap_labels(mlpc_prox(A-t*g,A,t*la,o),aCap);
                e=H*A1'-Y; rc=la*cost(A1);
            elseif b==2
                B1=mlpc_prox(keep_rows(B-t*g,floor(s/3)),B,t*la*w,o);
                H1=combine(T,B1,lift);e=H1*A'-Y; rc=la*cost(B1);
            else
                C1=mlpc_prox(C-t*g,C,t*lc,o);
                u1=mlpc_prox(keep_rows(u-t*g2,fCap),u,t*lc,o);
                [T1,H1]=forward(C1,u1,B,Z,blocks,inds,bias,lift);e=H1*A'-Y;
                rc=lc*(cost(C1)+cost(u1));
            end
            ls=sum(e(:).^2);
            if isfinite(ls+rc)&&ls+rc<=loss+reg(b),ok=true;break;end
            t=t/2;
        end
        btCount=btCount+bt;
        if ~ok, steps(b)=0;continue;end
        acceptedCount(b)=acceptedCount(b)+1;
        if b==1
            mag=norm(A1-A,'fro')^2; A=A1;
        elseif b==2
            mag=sum(sum((B1-B).^2,2)./w); B=B1;H=H1;
        else
            mag=norm(C1-C,'fro')^2+norm(u1-u)^2; C=C1;u=u1;T=T1;H=H1;
        end
        steps(b)=min(1.35*t,max(.5*t,mag/max(eps,2*norm(e-E,'fro')^2)));
        loss=ls;reg(b)=rc;E=e;
    end
    if min(reg)>1e-25
        z=exp((mean(log(reg))-log(reg))/degree);
        A=A*z(1);B=B*z(2);C=C*z(3);u=u*z(3);
        for j=1:s,T{j}=T{j}*z(3);end
        H=H/z(1);reg=reg.*z.^degree;steps=steps.*z.^2;
    end
    obj(it+1)=loss+sum(reg);
    if abs(obj(it)-obj(it+1))<=o.tol*max(eps,obj(it)),status='relative_change';break;end
end
% Unpack only at the API boundary. For high-dimensional text the resulting
% matrix stays sparse, including when computing the latent Weber metric.
cells=cell(1,s);cells{1}=sparse([C(:,1:r);u(1:r)]);
for j=2:s
    [i0,j0,x0]=find(C(inds{j-1},r+1:end));
    cells{j}=sparse([inds{j-1}(i0(:));d*ones(r,1)],[j0(:);(1:r)'],...
        [x0(:);u((j-1)*r+(1:r))'],d,r);
end
core=[cells{:}];
if d*r*s<2e6,core=full(core);end
model=struct('A',A,'B',B,'C',core,'opt',o,'n',n,'d',d,'labels',r,'neighbors',N);
h=struct('objective',obj(1:it+1),'loss',loss,'regularizers',reg,'n_iter',it,...
    'status',status,'backtracks',btCount,'accepted',acceptedCount,'seconds',toc(timer));
end

function [tmp,L]=forward(c0,u0,b0,Z,blocks,inds,bias,lift)
s=size(b0,2);r=size(c0,2)/2;
tmp=cell(1,s);
tmp{1}=bsxfun(@plus,Z*c0(:,1:r),bias*u0(1:r));
for jj=2:s
    tmp{jj}=bsxfun(@plus,blocks{jj-1}*c0(inds{jj-1},r+1:end),bias*u0((jj-1)*r+(1:r)));
end
if ~isempty(lift)
    for jj=1:s,tmp{jj}=[tmp{jj};tmp{jj}];end
end
L=combine(tmp,b0,lift);
end

function L=combine(tmp,b0,lift)
n=size(tmp{1},1);L=zeros(size(tmp{1}));
if ~isempty(lift)
    D=lift*b0;
    for kk=1:numel(tmp),L=L+bsxfun(@times,tmp{kk},D(:,kk));end
    return
end
for kk=1:numel(tmp)
    L=L+bsxfun(@times,tmp{kk},b0(1:n,kk)+b0(end,kk));
end
end

function Z=keep_rows(Z,k)
if k>=size(Z,2),return;end
[~,ord]=sort(abs(Z),2,'descend');
Z(bsxfun(@plus,(1:size(Z,1))',(ord(:,k+1:end)-1)*size(Z,1)))=0;
end

function Z=cap_labels(Z,limit)
% Reserve the strongest surviving coefficient in each nonempty label row.
v=abs(Z);[~,j]=max(v,[],2);
limit=min(limit,floor(nnz(any(Z,2))*size(Z,2)/4));
I=find(any(Z,2));v(sub2ind(size(v),I,j(I)))=Inf;
[~,ord]=sort(v(:),'descend');Z(ord(limit+1:end))=0;
end
