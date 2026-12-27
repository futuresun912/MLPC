function [scores,parts]=mlpc_predict(m,X,NX,k)
%MLPC_PREDICT Inductive scores via the k-neighbor Weber problem, Eq. 7.
% NX optional features for cosine search. They must match opt.neighbor_x.
% The local model geometry is Frobenius on L by D coefficients. Negative
% similarities are clipped to zero. No positive neighbors means global only.
if nargin<3||isempty(NX), NX=X; end
if nargin<4, k=5; end
X=double(X); NX=double(NX);
if size(X,2)~=m.d||size(NX,1)~=size(X,1)||size(NX,2)~=size(m.neighbors,2)||...
        k<1||k~=floor(k)||~isfinite(k)||any(~isfinite(nonzeros(X)))||any(~isfinite(nonzeros(NX)))
    error('MLPC:predict','Invalid query shape, neighborhood size or nonfinite features.');
end
n=size(X,1); r=size(m.A,2); s=size(m.B,2); k=min(m.n,k);
T=full(X*m.C);
common=mlpc_contract(T,repmat(m.B(end,:),n,1),r)*m.A';
ids=zeros(n,k); weights=zeros(n,k); med=zeros(n,s);
if ~strcmp(m.opt.mode,'global') && any(any(m.B(1:end-1,:)))
    search=normalize_rows(m.neighbors); query=normalize_rows(NX);
    for start=1:512:n
        I=start:min(start+511,n);
        sim=full(query(I,:)*search');
        for j=1:k
            [v,u]=max(sim,[],2);
            weights(I,j)=max(0,v); ids(I,j)=u;
            sim(sub2ind(size(sim),(1:numel(I))',u))=-inf;
        end
    end
    F=reshape(m.C,m.d*r,s);
    if issparse(m.C)
        % Blockwise Gram avoids an unsupported 3-D sparse reshape.
        G=zeros(s); AtA=m.A'*m.A;
        for j=1:s
            % Dense BLAS on occupied rows avoids a large sparse-by-dense
            % product. Limit the size of the temporary block and keep
            % extremely sparse channels on the sparse path.
            if m.d*r>=1e5 && m.d*r<=8e6 && nnz(F(:,j))>m.d*r/100
                Cj=m.C(:,(j-1)*r+(1:r));
                rows=any(Cj,2); V=zeros(m.d,r);
                V(rows,:)=full(Cj(rows,:))*AtA;
            else
                V=reshape(F(:,j),m.d,r)*AtA;
            end
            G(:,j)=F'*V(:);
        end
    else
        R=reshape(permute(reshape(m.C,m.d,r,s),[1,3,2]),m.d*s,r);
        U=R*(m.A'*m.A);
        G=F'*reshape(permute(reshape(U,m.d,s,r),[1,3,2]),m.d*r,s);
    end
    med=weber(m.B,ids,weights,(G+G')/2);
end
individual=mlpc_contract(T,med,r)*m.A';
scores=common+individual;
if nargout>1
    parts=struct('globalScores',common,'local',individual,'Bquery',med,...
                 'indices',ids,'similarity',weights);
end
end

function A=normalize_rows(A)
A=spdiags(1./max(sqrt(full(sum(A.^2,2))),eps),0,size(A,1),size(A,1))*A;
end

function M=weber(B,ids,w,G)
% Weiszfeld with the subgradient correction at coincident sites.
[n,k]=size(ids); s=size(B,2);
P=reshape(B(ids(:),:),n,k,s);
w=bsxfun(@rdivide,w,max(sum(w,2),eps));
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
    if max(abs(step(:)))<=1e-8*max(1,max(abs(M(:)))), break; end
end
end
