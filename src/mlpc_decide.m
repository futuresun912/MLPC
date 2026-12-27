function H=mlpc_decide(S,rule)
%MLPC_DECIDE Apply a validation-fitted multilabel decision rule.
H=bsxfun(@ge,S,rule.threshold);
if rule.atleastone
    ids=find(~any(H,2));
    [~,j]=max(S(ids,:),[],2);
    H(sub2ind(size(H),ids(:),j(:)))=true;
end
end
