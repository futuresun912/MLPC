function U=mlpc_local_v4_map(N,G,map)
%MLPC_LOCAL_V4_MAP Cosine coordinates for personalized TT transfer.
switch map.kind
    case 'joint'
        % Equally weight feature and score angles when both are defined.
        U=[unit_rows(N),unit_rows(G)];
    case 'robust'
        U=bsxfun(@times,tanh(N),map.weight);
    otherwise
        error('MLPC:localMap','Unknown local embedding.');
end
U=unit_rows(U);
end

function Z=unit_rows(Z)
n=size(Z,1);
Z=spdiags(1./max(eps,sqrt(full(sum(Z.^2,2)))),0,n,n)*Z;
end
