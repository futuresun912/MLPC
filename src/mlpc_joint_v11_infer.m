function [S,H,q]=mlpc_joint_v11_infer(p,X)
%MLPC_JOINT_V11_INFER Apply the frozen mixture and validation rule.
% Every query uses only its own features and the stored training data.
Z=mlpc_joint_v10_map(X,p.features);
m=p.model;a=p.anchor;U=mlpc_joint_v11_map(X,p);
% Global TT uses only channel one with the remaining channels zero.
G=full(Z*m.C(:,1:m.labels))*m.B(end,1)*m.A';
L=zeros(size(G));n=size(X,1);
batch=max(1,floor(1e6/m.n));
for i=1:batch:n
    rows=i:min(i+batch-1,n);
    D=full(U(rows,:)*a.centers');
    W=exp(a.beta*bsxfun(@minus,D,max(D,[],2)));
    L(rows,:)=bsxfun(@rdivide,W,sum(W,2))*a.codes;
end
S=mlpc_joint_v10_offset(p,X,(1-a.gain)*G+a.gain*L);
if nargout>1,H=mlpc_decide(S,p.rule);end
if nargout>2
    q=struct('common',G,'local',L);
    q.globalOnly=mlpc_joint_v10_offset(p,X,G);
    q.anchorOnly=mlpc_joint_v10_offset(p,X,L);
    q.pooled=mlpc_joint_v10_offset(p,X,bsxfun(@plus,(1-a.gain)*G,a.gain*full(mean(a.codes,1))));
end
end
