function [S,H,T]=mv_forward(X,F,c,B)
% Coefficients for each boundary index are contiguous within a row.
% Retain suffixes and projected cores only when requested by the caller.
n=size(B,1);V=numel(X);r=c.r;
if nargout>1,H=cell(1,V+1);H{end}=B;end
if nargout>2,T=cell(1,V);end
for i=V:-1:1
    projection=full(X{i}*F{i+1});
    if c.cp
        B=projection.*B;
    else
        projection=reshape(projection,n,r(i),r(i+1));
        B=mv_right(projection,B,c.o);
    end
    if nargout>1,H{i}=B;end
    if nargout>2,T{i}=projection;end
    clear projection
end
S=B*F{1}';
end
