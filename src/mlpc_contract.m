function H=mlpc_contract(T,B,r)
% T = X*C, each consecutive r columns correspond to one right TT channel.
n=size(T,1); s=size(B,2);
H=sum(bsxfun(@times,reshape(full(T),n,r,s),reshape(B,n,1,s)),3);
end
