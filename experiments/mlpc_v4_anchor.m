function [anchor,h,grid]=mlpc_v4_anchor(name,X,Y,Q,V,seed)
%MLPC_V4_ANCHOR Same global validation search as the V3 Fig. 4 controls.
plan=mlpc_shortlist(name);
grid=zeros(size(plan,1),1);best=-Inf;
for k=1:size(plan,1)
    a=plan(k,:);
    opt=struct('map',a(1),'warm_lambda',a(2),'lambda1',a(3),'lambda2',a(4),...
        'max_iter',a(5),'local_scale',a(6),'cold',logical(a(7)),...
        'seed',seed,'gamma',a(9),'mode','global');
    [q,t]=mlpc_sparse_train(X,Y,Q,V,opt);grid(k)=q.quality;
    if grid(k)>best,best=grid(k);anchor=q;h=t;end
end
end
