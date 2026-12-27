function [loss,G] = mvmlpc_loss(X,Y,F,r)
%MVMLPC_LOSS Squared training error and its derivatives, without penalties.
% F = {A, C1, ..., CV, B'} uses effective (already masked) factors.
n = size(Y,1); V = numel(X);
U = bsxfun(@plus,F{end}(1:n,:),F{end}(n+1,:));
[P,H,T] = mv_contract(X,F,r,U);
E = P-Y;
loss = sum(E(:).^2);
if nargout < 2, return; end
G = cell(size(F));
G{1} = 2*E'*H{1};
left = 2*E*F{1};
for v = 1:V
    a = reshape(left,n,r(v),1);
    b = reshape(H{v+1},n,1,r(v+1));
    paired = reshape(bsxfun(@times,a,b),n,r(v)*r(v+1));
    G{v+1} = X{v}'*paired;
    left = reshape(sum(bsxfun(@times,T{v},a),2),n,r(v+1));
end
G{end} = [left; sum(left,1)];
end
