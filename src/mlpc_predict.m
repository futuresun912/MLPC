function [scores,parts,pool]=mlpc_predict(m,X,NX,k)
%MLPC_PREDICT Inductive scores via the k-neighbor Weber problem, Eq. 7.
% NX optional features for cosine search. They must match opt.neighbor_x.
% The local model geometry is Frobenius on L by D coefficients. Negative
% similarities are clipped to zero. No positive neighbors means global only.
% Opt in with m.fastWeber=true after build_weber_v7. Fixed loops may be tiled.
% Optional pool scores use the training mean at nonisolated queries only.
% personalGain scales deviations from that mean, leaving the cores intact.
if nargin<3||isequal(size(NX),[0 0]), NX=X; end
if nargin<4, k=5; end
X=double(X); NX=double(NX);
if size(X,2)~=m.d||size(NX,1)~=size(X,1)||size(NX,2)~=size(m.neighbors,2)||...
        k<1||k~=floor(k)||~isfinite(k)||any(~isfinite(nonzeros(X)))||any(~isfinite(nonzeros(NX)))
    error('MLPC:predict','Invalid query shape, neighborhood size or nonfinite features.');
end
n=size(X,1); r=size(m.A,2); s=size(m.B,2); k=min(m.n,k);
nativeSparse=isfield(m,'nativeSparse') && isequal(m.nativeSparse,true) && ...
    exist('mlpc_sparse_v11_mex','file')==3;
if isfield(m,'contraction')
    plan=m.contraction;
    if nativeSparse && issparse(X) && issparse(plan.transposed)
        T=mlpc_sparse_v11_mex(plan.transposed,X',0)';
    elseif n>=128 && isfield(plan,'rows')
        T=zeros(n,r*s);
        for j=1:s
            T(:,(j-1)*r+(1:r))=X(:,plan.rows{j})*plan.coef{j};
        end
    else
        T=full(plan.transposed*X')';
    end
else
    T=full(X*m.C);
end
common=mlpc_contract(T,repmat(m.B(end,:),n,1),r)*m.A';
ids=zeros(n,k); weights=zeros(n,k); med=zeros(n,s);
if ~strcmp(m.opt.mode,'global') && any(any(m.B(1:end-1,:)))
    if isfield(m,'weberCache')
        search=m.weberCache.centers;G=m.weberCache.gram;
    else
        [search,G]=mlpc_weber_geometry(m);
    end
    query=normalize_rows(NX);
    if nativeSparse && issparse(search) && issparse(query) && k<=32
        [ids,weights]=mlpc_sparse_v11_mex(search,query',double(k));
    else
        for start=1:512:n
            I=start:min(start+511,n);
            if isfield(m,'contraction') && numel(I)<128
                sim=full(search*query(I,:)')';
            else
                sim=full(query(I,:)*search');
            end
            for j=1:k
                [v,u]=max(sim,[],2);
                weights(I,j)=max(0,v); ids(I,j)=u;
                if j<k,sim(sub2ind(size(sim),(1:numel(I))',u))=-inf;end
            end
        end
    end
    fixed=isfield(m,'fixedWeber') && m.fixedWeber;
    native=isfield(m,'fastWeber') && isequal(m.fastWeber,true);
    med=weber(m.B,ids,weights,(G+G')/2,fixed,native);
end
individual=mlpc_contract(T,med,r)*m.A';
adjust=isfield(m,'personalGain') && m.personalGain~=1;
if nargout>2||adjust
    center=bsxfun(@times,double(weights(:,1)>0),mean(m.B(1:end-1,:),1));
    pool=mlpc_contract(T,center,r)*m.A';
    if adjust
        individual=pool+m.personalGain*(individual-pool);
        med=center+m.personalGain*(med-center);
    end
end
scores=common+individual;
if nargout>1
    parts=struct('globalScores',common,'local',individual,'Bquery',med,...
                 'indices',ids,'similarity',weights);
end
end

function A=normalize_rows(A)
A=spdiags(1./max(sqrt(full(sum(A.^2,2))),eps),0,size(A,1),size(A,1))*A;
end

function M=weber(B,ids,w,G,fixed,native)
% Weiszfeld with the subgradient correction at coincident sites.
[n,k]=size(ids); s=size(B,2);
w=bsxfun(@rdivide,w,max(sum(w,2),eps));
if native && n>0 && (n<=128 || fixed) && k<=16 && s>0 && s<=128 && ...
        isa(B,'double') && isa(G,'double') && isreal(B) && isreal(G) && ...
        isreal(w) && exist('mlpc_weber_v7_mex','file')==3
    cutoff=1e-12*max(1,sqrt(norm(G,'fro')));
    % The fixed loop has no cross-row reduction. Tile it without changing
    % adaptive stopping for large batches or the existing MEX interface.
    M=zeros(n,s);
    for first=1:128:n
        I=first:min(first+127,n);
        u=ids(I,:);
        M(I,:)=mlpc_weber_v7_mex(full(B(u(:),:)),w(I,:),full(G),cutoff,fixed);
    end
    return
end
P=reshape(B(ids(:),:),n,k,s);
M=reshape(sum(bsxfun(@times,P,w),2),n,s);
if n==0, return; end
cutoff=1e-12*max(1,sqrt(norm(G,'fro')));
for it=1:64
    E=reshape(bsxfun(@minus,P,reshape(M,n,1,s)),n*k,s);
    d=sqrt(max(0,reshape(sum((E*G).*E,2),n,k)));
    hit=d<=cutoff;
    a=w./max(d,realmin); a(hit)=0;
    den=sum(a,2);
    cand=reshape(sum(bsxfun(@times,P,a),2),n,s);
    cand=bsxfun(@rdivide,cand,max(den,eps));
    step=cand-M;
    % Away from all sites the subgradient multiplier is exactly one.
    % Form the second quadratic only for positive coincident mass.
    mass=sum(w.*hit,2);
    rows=find(mass>0 & den>0);
    if ~isempty(rows)
        D=step(rows,:);
        g=den(rows).*sqrt(max(0,sum((D*G).*D,2)));
        f=max(0,1-mass(rows)./max(g,eps));
        step(rows,:)=bsxfun(@times,D,f);
    end
    step(den==0,:)=0;
    M=M+step;
    if ~fixed && max(abs(step(:)))<=1e-8*max(1,max(abs(M(:)))), break; end
end
end
