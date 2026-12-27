function [scores,H,T] = mv_contract(X,F,r,U)
% Contract a TT from right to left. H{v} contains one r(v)-vector per sample.
% F = {A,C1,...,CV,Btransposed}. Each row of Cv is a column-major slice.
n = size(U,1); V = numel(X);
H = cell(1,V+1); T = cell(1,V);
H{V+1} = U;
for v = V:-1:1
    T{v} = reshape(full(X{v}*F{v+1}),n,r(v),r(v+1));
    h = reshape(H{v+1},n,1,r(v+1));
    H{v} = reshape(sum(bsxfun(@times,T{v},h),3),n,r(v));
end
scores = H{1}*F{1}';
end
