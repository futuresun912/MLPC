function test_joint_v10()
%TEST_JOINT_V10 Invariants of the matched representation and TT interventions.
% Synthetic finite, duplicated and isolated rows, including a hidden label.
state=rng;guard=onCleanup(@()rng(state)); %#ok<NASGU>
rng(10081,'twister');
for kind=1:3
    X=randn(34,15);Q=randn(11,15);T=randn(13,15);
    Y=double(rand(34,8)>.72);V=double(rand(11,8)>.7);
    Y(:,end)=0;Y(:,1)=1;
    X(2,:)=X(1,:);Q(1,:)=X(1,:);
    if kind==1,Y(1,:)=0;end
    if kind==3
        X=sparse(X>.75);Q=sparse(Q>.75);T=sparse(T>.75);T(1,:)=0;
    end
    for mode={'joint','local','global'}
        saved=rng;
        [p,h]=mlpc_joint_v10(X,Y,Q,V,mode{1});
        assert(isequal(saved,rng));
        assert(isequal(p.recipeID,3+kind+(kind==3)));
        assert(all(diff(h.objective)<=1e-9)&&diff(h.mse)<=1e-10);
        z=mlpc_joint_v10(X,Y,Q,1-V,mode{1});
        assert(isequal(p.features,z.features)&&...
            isequal(rmfield(p.model,'personalGain'),rmfield(z.model,'personalGain')));
        assert(isequal(h.scores,mlpc_joint_v10_infer(p,Q)));
        [s,H,q]=mlpc_joint_v10_infer(p,T);
        assert(isequal(H,mlpc_decide(s,p.rule)));
        assert(norm(s(1:3,:)-mlpc_joint_v10_infer(p,T(1:3,:)),'fro')<1e-9);
        assert(isequal(q.raw,q.globalScores+q.local));
        if kind==3
            assert(~any(q.local(1,:))&&~any(q.pool(1,:))&&s(1,end)==0);
            assert(all(s(:,end)>=0 & s(:,end)<1/(p.model.n+2)));
        end
        if strcmp(mode{1},'global')
            assert(~any(q.local(:)) && p.model.personalGain==1);
        elseif strcmp(mode{1},'local')
            assert(~any(q.globalScores(:)));
        else
            ref=p.features;
            [Z,~]=mlpc_joint_v10_map(T,p.features);
            c=p.model;nc=size(c.B,2);
            for i=1:size(T,1)
                score=c.A*reshape(full(Z(i,:)*c.C),[],nc)*(c.B(end,:)+q.Bquery(i,:))';
                assert(norm(score'-q.raw(i,:))<1e-9);
            end
        end
        assert(isequal(ref,p.features));
    end
end
% Exact copies stay together across every test, validation and train set.
rows=[1 2 1 5 4 3 9 2 7 1 7 3 8]';
Y=sparse([rows,rows.^2]);used=zeros(size(rows));
for j=1:5
    [i,v,t,f]=grouped_joint_v10(Y,j);
    assert(isequal(sort([i;v;t]),(1:numel(rows))'));
    assert(isempty(intersect(rows(i),rows(v)))&&isempty(intersect(rows(i),rows(t))));
    assert(isempty(intersect(rows(v),rows(t)))&&all(f(t)==j));
    used(t)=used(t)+1;
end
assert(all(used==1));
disp('PASS V10 matched maps, calibration isolation, TT contractions, cold labels and groups.');
end
