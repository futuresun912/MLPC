function [p,h]=mlpc_local_v4(anchor,X,Y,Q,V,fixedGain)
%MLPC_LOCAL_V4 Fit sparse TT sample channels over a frozen global anchor.
% Training neighbors exclude the sample itself. Validation selects a
% single transfer gain with the original global threshold held fixed.
% X,Y must be the original training rows used to fit anchor. Q,V are a
% separate validation set. The graph uses in-sample global scores and
% omits self edges. It is not a cross-fitted prediction procedure.
% Predict with mlpc_local_v4_infer so the same cosine embedding is used.
% H.log has columns [training smoothing fraction, gain, quality].
% H.scores(:,:,j) is the validation score matrix of candidate row j.
% For a development refit only, use Q=[], V=[] and a frozen sixth argument.
m=anchor.model;n=m.n;r=m.labels;
refit=nargin==6;
if refit
    validateattributes(fixedGain,{'numeric'},{'real','scalar','finite','nonnegative'});
    if ~isempty(Q)||~isempty(V),error('MLPC:local','Omit validation inputs when refitting.');end
    Q=X([],:);V=Y([],:);
end
if ~strcmp(m.opt.mode,'global')||~ismember(anchor.map,[1 2])||~isempty(anchor.prior)||...
        ~isequal(size(Y),[n r])||size(X,1)~=n||size(X,2)~=anchor.width||...
        issparse(X)~=anchor.features.text||size(Q,2)~=anchor.width||...
        ~isequal(size(V),[size(Q,1) r])||(~refit&&isempty(V))||any(Y(:)~=0&Y(:)~=1)||...
        any(V(:)~=0&V(:)~=1)||r>59||~isreal(X)||~isreal(Q)
    error('MLPC:local','Expected a map 1 or 2 global anchor and aligned data with up to 59 labels.');
end
[Z,N]=mlpc_features(X,anchor.features);
if ~isequal(N,m.neighbors)
    error('MLPC:order','Use the original training rows in exactly the same order.');
end
Y=full(double(Y));V=full(double(V));
F=mlpc_sparse_infer(anchor,X);
if ~refit,G=mlpc_sparse_infer(anchor,Q);end
p=anchor;p.local_gain=0;p.smooth=0;
if refit
    p.quality=NaN;
    if fixedGain==0,h=struct('choice',1);return;end
else
    p.quality=quality(p,G,V);
end
if issparse(X)
    kind='residual'; gains=[.15 .3];
elseif ~anchor.rule.atleastone
    kind='robust'; gains=[.15 .3];
else
    kind='blend'; gains=[.25 .5];
end
[q,h.fit]=local_fit(anchor,N,F,Y,full(Z(1,end)),kind);
if refit
    assert(ismember(fixedGain,gains),'Use a previously fitted gain.');
    p=q;p.local_gain=fixedGain;p.model.B(1:n,:)=fixedGain*p.model.B(1:n,:);
    h.choice=1+find(gains==fixedGain,1);
    return
end
h.choice=1;h.scores=zeros([size(G),1+numel(gains)]);h.scores(:,:,1)=G;
h.log=zeros(1+numel(gains),3);h.log(1,:)=[0 0 p.quality];
B=q.model.B(1:n,:);
for j=1:numel(gains)
    q.local_gain=gains(j);q.model.B(1:n,:)=gains(j)*B;
    S=mlpc_local_v4_infer(q,Q);
    val=quality(q,S,V);h.scores(:,:,j+1)=S;
    h.log(j+1,:)=[q.smooth gains(j) val];
    if val>p.quality+1e-12
        p=q;p.quality=val;h.choice=j+1;
    end
end
end

function [p,h]=local_fit(p,N,F,Y,bias,kind)
m=p.model;n=m.n;r=m.labels;
map=struct('kind','joint');
if strcmp(kind,'robust')
    % Bound leverage of extreme inputs. Learn salience from training
    % covariances with the centered labels of each class.
    target=bsxfun(@rdivide,bsxfun(@minus,Y,mean(Y,1)),sqrt(max(1,sum(Y,1))));
    map.kind='robust';map.weight=max(abs(tanh(N)'*target),[],2)';
end
U=mlpc_local_v4_map(N,F,map);
W=loo_graph(U,min(15,n-1));
switch kind
    case 'residual'
        D=W*(Y-F);atten=0;p.smooth=1;
    case 'robust'
        D=.5*(Y+W*Y);atten=.35;p.smooth=.5;
    case 'blend'
        D=W*Y;atten=1;p.smooth=1;
end
D(:,p.unseen)=0;
sc=sqrt(sum(m.A.^2,1));sc(sc<1e-12)=1;
A=bsxfun(@rdivide,m.A,sc);
s=max(20,10*ceil((r+1)/10));
[B,h]=sparse_codes(D,A,floor(s/3)-(atten>0),m.opt);
m.neighbors=U;p.local_map=map;h.attenuation=atten;h.recipe=kind;
m.C=[sparse(m.C(:,1:r)),sparse(repmat(m.d,1,r),1:r+1:r*r,1./(sc*bias),m.d,r*(s-1))];
% All local rows use the same attenuation along the global channel.
% Translation leaves pairwise Weber distances unchanged.
w=m.B(end,1);m.B=zeros(n+1,s);m.B(end,1)=w;
m.B(1:n,1)=-atten*w;m.B(1:n,2:r+1)=B;
m.opt.mode='joint';m.opt.r2=s;p.model=m;
end

function [B,h]=sparse_codes(D,A,cap,o)
% Fixed dictionary subproblem with the exclusive penalty and a row cap.
B=zeros(size(D));t=.5/max(eps,norm(A)^2);lambda=.005;
traj=zeros(51,1);traj(1)=sum(D(:).^2);
for i=1:50
    Z=B-2*t*((B*A'-D)*A);
    if cap<size(B,2)
        [~,idx]=sort(abs(Z),2,'descend');n=size(Z,1);
        Z(bsxfun(@plus,(1:n)',n*(idx(:,cap+1:end)-1)))=0;
    end
    candidate=mlpc_prox(Z,B,t*lambda,o);
    loss=norm(D-candidate*A','fro')^2+lambda*mlpc_penalty(candidate,o);
    if loss>traj(i),traj(i+1)=traj(i);break;end
    B=candidate;traj(i+1)=loss;
    if traj(i)-loss<=1e-7*max(eps,traj(i)),break;end
end
h=struct('objective',traj(1:i+1),'iterations',i,'lambda',lambda);
end

function W=loo_graph(U,k)
n=size(U,1);index=zeros(n,k);val=index;
for start=1:256:n
    I=start:min(start+255,n);
    S=full(U(I,:)*U');
    S(sub2ind(size(S),(1:numel(I))',I'))=-inf;
    for j=1:k
        [score,col]=max(S,[],2);index(I,j)=col;val(I,j)=max(score,0).^3;
        S(sub2ind(size(S),(1:numel(I))',col))=-inf;
    end
end
val=bsxfun(@rdivide,val,max(eps,sum(val,2)));
W=sparse(repmat((1:n)',k,1),index(:),val(:),n,n);
end

function val=quality(p,S,V)
z=mlpc_metrics(V,S,mlpc_decide(S,p.rule));
a=z.auc_label;if ~isfinite(a),a=z.auc;end
val=(z.acc+z.macro+z.micro+z.auc+2*a)/6;
end
