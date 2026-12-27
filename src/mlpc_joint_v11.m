function [p,h]=mlpc_joint_v11(X,Y,Q,V,seed)
%MLPC_JOINT_V11 Add regularized local intercepts to a projected global TT.
% [p,h]=mlpc_joint_v11(X,Y,Q,V,17); [S,H]=mlpc_joint_v11_infer(p,T);
% This two-stage extension replaces Weber transfer by a cosine softmax.
% On a separate historical validation pilot the three branches selected
% fixed local gains and temperatures. V calibrates decision thresholds only.
if nargin<5,seed=17;end
[p,h]=mlpc_joint_v10(X,Y,Q,V,'global',seed);
Y=full(double(Y));target=Y;m=p.model;r=m.labels;
if p.features.text
    gain=.35;beta=12;
elseif p.features.bounded
    gain=.15;beta=48;
else
    gain=.55;beta=12;
end
s=max(10,r+1);
% Minimize .5*||b-y||^2+.01*||b||_1^2 with at most floor(s/3)
% nonzeros. Binary positive ties favor the rarer training labels.
cap=floor(s/3);[~,order]=sort(bsxfun(@rdivide,Y,1+sum(Y,1)),2,'descend');
if cap<r
    Y(bsxfun(@plus,(1:m.n)',m.n*(order(:,cap+1:end)-1)))=0;
end
B=bsxfun(@rdivide,Y,1+.02*sum(Y,2));
p.anchor=struct('codes',sparse(B),'gain',gain,'beta',beta,'channels',s,'salience',[]);
% Normalize the local similarity separately from the global feature map.
if ~p.features.text && p.features.bounded
    [~,U]=mlpc_features(X,p.features.base);
    R=bsxfun(@rdivide,bsxfun(@minus,target,mean(target,1)),sqrt(max(1,sum(target,1))));
    p.anchor.salience=sqrt(max(abs(tanh(U)'*R),[],2))';
end
p.anchor.centers=mlpc_joint_v11_map(X,p);
h.globalRule=p.rule;
[S,~,q]=mlpc_joint_v11_infer(p,Q);
[h.anchorRule,~,h.anchorValidation]=mlpc_calibrate(target,q.anchorOnly,V);
[p.rule,p.quality,h.validation]=mlpc_calibrate(target,S,V);
h.scores=S;h.parts=q;
end
