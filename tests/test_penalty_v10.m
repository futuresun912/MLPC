function test_penalty_v10()
%TEST_PENALTY_V10 Matched initialization, feasible readout and isolation.
previous=rng;restore=onCleanup(@()rng(previous)); %#ok<NASGU>
rng(10187,'twister');
for txt=[false,true]
    X=randn(36,14);Q=randn(15,14);Y=double(rand(36,7)>.6);V=double(rand(15,7)>.6);
    if txt,X=sparse(X>.45);Q=sparse(Q>.45);end
    for label={'p22','p21','p12','p11','ridge'}
        arm=label{1};
        state=rng;
        [p,h,lean,anchor]=mlpc_penalty_v10(X,Y,Q,V,arm,17,[.001,1]);
        assert(isequal(state,rng));
        assert(anchor.index==2 && all(h(1).start_zero==0));
        for i=1:2
            row=h(i);
            assert(all(isfinite(row.objective))&&all(diff(row.objective)<=1e-7));
            assert(abs(row.objective(1)-row.initial_loss-row.ratio*sum(row.reference))...
                <1e-8*max(1,row.objective(1)));
            assert(all(row.z>=0 & row.z<=1));
        end
        if strcmp(arm,'p22')
            z=h(1).reference;loss=h(1).initial_loss;
        else
            assert(all(abs(h(1).reference-z)<1e-8*max(1,z)));
            assert(abs(h(1).initial_loss-loss)<1e-8*max(1,loss));
        end
        [~,k]=max([h.quality]);assert(p.index==k);
        f=find([h.feasible]);
        if isempty(f)
            assert(lean.index==k && ~lean.feasible);
        else
            [~,t]=max([h(f).quality]);assert(lean.index==f(t)&&lean.feasible);
        end
        [A,H]=mlpc_infer(p,Q);b=h(p.index);
        assert(isequal(A,b.validation) && isequal(H,mlpc_decide(A,b.rule)));
        if ~strcmp(arm,'ridge')
            [theta,raw,reg]=mlpc_selectors(anchor.model);
            for key={'A','B','C'}
                c=key{1};u=theta.(c);m=anchor.model.(c);
                assert(norm(raw.(c).*u-m,'fro')<1e-8*max(1,norm(m,'fro')));
                assert(all(abs(sum(u.^anchor.model.opt.q,2)-1)<1e-8));
                assert(abs(diff(reg.(c)))<1e-8*max(1,max(reg.(c))));
            end
        end
        % Validation labels cannot alter the fixed-cost training fit.
        [~,~,~,other]=mlpc_penalty_v10(X,Y,Q,1-V,arm,17,1);
        assert(isequal(other.model,anchor.model));
        [x,u,y,zz]=mlpc_penalty_v10(X,Y,[],[],arm,17,1);
        assert(isempty(x)&&isempty(y)&&isempty(zz)&&isempty(u.validation)&&isnan(u.quality));
        assert(isequal(u.occ,h(2).occ)&&isequal(u.objective,h(2).objective));
    end
end
disp('PASS V10 matched per-core penalties, feasible readout and fixed-cost isolation.');
end
