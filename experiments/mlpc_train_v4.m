function [p,h]=mlpc_train_v4(name,X,Y,Q,V,seed)
%MLPC_TRAIN_V4 Benchmark configurations with disjoint validation inputs.
% The string selects a representation. It never selects a metric.
if nargin<6,seed=17;end
switch name
    case {'birds','emotions','genbase_control'}
        ds=name;if strcmp(ds,'genbase_control'),ds='genbase';end
        [anchor,trace,grid]=mlpc_v4_anchor(ds,X,Y,Q,V,seed);
        [p,h]=mlpc_local_v4(anchor,X,Y,Q,V);
        h.anchor=trace;h.grid=grid;p.recipe='local4';
    case 'genbase'
        plan=rank_shortlist_v3(name,'joint',seed);
        [p,h]=mlpc_rank_train(X,Y,Q,V,plan);p.recipe='rank';
    case 'medical'
        [p,h]=mlpc_tail_v4(X,Y,Q,V,seed);p.recipe='tail4';
    case 'yeast'
        [p,h]=mlpc_yeast_v4(X,Y,Q,V,seed);p.recipe='yeast4';
    case 'rcv1s2'
        a=mlpc_shortlist(name);
        o=struct('map',a(1),'warm_lambda',a(2),'lambda1',a(3),'lambda2',a(4),...
            'max_iter',a(5),'local_scale',a(6),'cold',logical(a(7)),...
            'seed',seed,'gamma',a(9),'mode','joint');
        [p,h]=mlpc_sparse_train(X,Y,Q,V,o);p.recipe='sparse';
    otherwise
        error('MLPC:dataset','Unknown V4 configuration.');
end
end
