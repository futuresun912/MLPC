function U = mv_prox(Z,t)
% Exact row-wise prox for t * ||u||_1^2, including all-zero rows.
if t==0, U = Z; return; end
a = sort(abs(Z),2,'descend');
k = 1:size(Z,2);
threshold = max(bsxfun(@rdivide,2*t*cumsum(a,2),1+2*t*k),[],2);
U = sign(Z).*max(0,bsxfun(@minus,abs(Z),threshold));
end
