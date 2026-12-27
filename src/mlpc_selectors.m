function [theta,raw,reg]=mlpc_selectors(m)
%MLPC_SELECTORS Recover a feasible explicit factorization (Theorem 1).
% raw.*theta gives the fitted effective core. All-zero groups receive a
% uniform feasible selector with zero raw coefficients.
if ~strcmp(m.opt.penalty,'exclusive'), error('Selectors require exclusive penalty.'); end
p=m.opt.p; q=m.opt.q; s=p*q/(p+q);
for key={'A','B','C'}
    name=key{1}; Z=m.(name);
    T=abs(Z).^s; T(sum(T,2)==0,:)=1;
    T=bsxfun(@rdivide,T,sum(T,2)).^(1/q);
    R=zeros(size(Z)); nz=T>0; R(nz)=Z(nz)./T(nz);
    theta.(name)=T; raw.(name)=R;
    reg.(name)=[sum(abs(R(:)).^p),mlpc_penalty(Z,m.opt)];
end
end
