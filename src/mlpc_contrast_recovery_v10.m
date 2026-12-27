function [codes,gain]=mlpc_contrast_recovery_v10(m)
%MLPC_CONTRAST_RECOVERY_V10 Optional same-individual prediction readout.
% [codes,gain]=mlpc_contrast_recovery_v10(m);
% H=mlpc_contract(Xnew*m.C,codes,size(m.A,2))*m.A';
% Xnew contains one new feature row per fitted individual, in fit order.
% Retain the mean map and shrink the fitted contrasts using an upper
% bound on the fraction of C coefficients constrained by training data.
% This is a heuristic prediction correction. The trained cores are not
% overwritten. The effective sample codes need not be sparse and are
% unsuitable for reporting raw support or predicting new individuals.
r=size(m.A,2);s=size(m.B,2);free=nnz(m.C);
assert(size(m.C,2)==r*s && size(m.B,1)>1 && free>0);
mask=reshape(any(m.C~=0,1),r,s);
D=bsxfun(@plus,m.B(1:end-1,:),m.B(end,:));
% Each sample output lies in the span of its reachable A columns.
% The sum of their ranks upper bounds the conditional training rank.
% With a shared edge mask and full row rank X the bound is attained.
[reachable,~,group]=unique(double(D~=0)*double(mask')>0,'rows');
count=0;
for i=1:size(reachable,1)
    count=count+nnz(group==i)*rank(m.A(:,reachable(i,:)));
end
gain=min(1,count/free);
center=mean(D,1);
codes=bsxfun(@plus,center,gain*bsxfun(@minus,D,center));
end
