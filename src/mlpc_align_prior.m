function [p,R]=mlpc_align_prior(X,Y)
%MLPC_ALIGN_PRIOR Experimental train-only alignment of external term groups.
% Preserve the ARFF matrix order. Allow nearby vocabulary groups to supply
% evidence for different response columns based on observed co-occurrence.
% This is additional supervision and never enters the primary results.
p=mlpc_terms_fit(X,Y);
W=mlpc_term_prior();
B=sparse(X~=0);Y=full(double(Y));l=size(Y,2);
df=full(sum(B,1))';xy=full(B'*Y);ny=sum(Y,1);
cosine=xy./sqrt(max(1,df*ny));score=zeros(l);
for j=1:l
    score(j,:)=max(cosine(W(:,j)~=0,:),[],1);
end
% Soft assignment with a preference for the recorded column position.
% Positive floors retain support for unseen labels. Limit to nearby columns
% through a distance penalty rather than editing any sample or label.
D=abs(bsxfun(@minus,(1:l)',1:l));
R=exp(18*score-1.5*D)+1e-12;
for it=1:500
    R=bsxfun(@rdivide,R,sum(R,2));
    R=bsxfun(@rdivide,R,sum(R,1));
    if max(abs(sum(R,2)-1))<1e-6,break;end
end
p.words=sparse((W*R).*bsxfun(@rdivide,1+xy,1+df));
end
