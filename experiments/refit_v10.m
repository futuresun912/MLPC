function q=refit_v10(name,X,Y,selected,seed)
%REFIT_V10 Rebuild a frozen V7 recipe on the full development set X,Y.
% selected is the model returned by fit_v7. For Yeast and RCV1-s2, only
% recipe and rule are needed since no fitted option is data-selected.
% Use the original seed. This procedure performs no further calibration.
if nargin<5,seed=17;end
rule=selected.rule;Y=full(double(Y));l=size(Y,2);
assert(numel(rule.threshold)==l && all(isfinite(rule.threshold)));
switch name
    case 'yeast'
        assert(strcmp(selected.recipe,'yeast6'));
        q=mlpc_yeast_v6_fit(X,Y,seed);
    case {'medical','genbase'}
        q=mlpc_rank_fit(X,Y,selected.options);
        if strcmp(name,'medical')
            assert(strcmp(selected.recipe,'tail7'));
            old=mlpc_tail_v4_terms(q,X,Y);
            q=mlpc_tail_v5_terms(q,X,Y);
            q.excess=old.tail;
            q=mlpc_tail_v7_setup(q,X,Y);
        else
            assert(strcmp(selected.recipe,'rank'));
        end
    case {'birds','emotions','rcv1s2'}
        text=strcmp(name,'rcv1s2');
        if text
            assert(strcmp(selected.recipe,'sparse')&&issparse(X));
            a=mlpc_shortlist(name);map=1;
            o=struct('warm_lambda',a(2),'lambda1',a(3),'lambda2',a(4),...
                'max_iter',a(5),'local_scale',a(6),'seed',seed,'mode','joint');
        else
            assert(strcmp(selected.recipe,'local4')&&~issparse(X));
            map=selected.map;
            o=rmfield(selected.model.opt,'r1');o.mode='global';o.r2=10;
            assert(o.seed==seed&&ismember(map,[1 2]));
        end
        state=struct('bias',1,'text',text,'transform',map);
        if text,state.bias=.1;end
        [Z,N,state]=mlpc_features(X,state);
        m=mlpc_sparse_fit(Z,Y,N,o);
        q=struct('width',size(X,2),'features',state,'model',m,'offset',zeros(1,l),...
            'prior',[],'unseen',false(1,l),'rarity',[],'map',map,'rule',rule);
        if ~text,q=mlpc_local_v4(q,X,Y,[],[],selected.local_gain);end
    otherwise
        error('MLPC:refit','Unknown dataset.');
end
q.rule=rule;q.recipe=selected.recipe;
end
