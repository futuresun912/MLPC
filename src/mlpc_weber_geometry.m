function [search,G]=mlpc_weber_geometry(m)
%MLPC_WEBER_GEOMETRY Query-independent cosine index and TT Gram matrix.
% Both quantities depend only on the fitted centers, A and C.
r=size(m.A,2);s=size(m.B,2);n=size(m.neighbors,1);
scale=1./max(sqrt(full(sum(m.neighbors.^2,2))),eps);
search=spdiags(scale,0,n,n)*m.neighbors;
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
end
