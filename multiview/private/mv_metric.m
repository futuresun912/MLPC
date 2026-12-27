function G = mv_metric(F,r)
% G satisfies ||W(b)-W(c)||_F^2 = (b-c)'*G*(b-c), without forming W.
G = F{1}'*F{1};
for v = 1:numel(r)-1
    d = size(F{v+1},1); a = r(v); b = r(v+1);
    C = reshape(F{v+1},d,a,b);
    left = G*reshape(permute(C,[2 1 3]),a,d*b);
    weighted = permute(reshape(left,a,d,b),[2 1 3]);
    G = reshape(C,d*a,b)'*reshape(weighted,d*a,b);
    G = (G+G')/2;
end
end
