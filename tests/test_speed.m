function test_speed()
%TEST_SPEED Regression tests for batched thresholds and sparse Weber geometry.
state=rng;cleanup=onCleanup(@()rng(state)); %#ok<NASGU>
rng(74,'twister');
% A single query can have zero mandatory fallback indices. On Octave,
% find(false) and max on an empty matrix originally had different shapes.
rule=struct('atleastone',true,'threshold',[.2 .2 .2]);
assert(isequal(mlpc_decide([.2 .1 .2],rule),logical([1 0 1])));
assert(isequal(mlpc_decide([.1 .1 0],rule),logical([1 0 0])));
for shape={[1 5],[5 1],[13 7],[42 26]}
    n=shape{1}(1);l=shape{1}(2);
    for force=[false true]
        train=double(rand(21,l)>.5);train(:,1)=1;
        if ~force,train(1,:)=0;end
        y=double(rand(n,l)>.6);
        score=randi([-4,24],n,l)/40;
        score(1,:)=.025;
        if ~force,score=sparse(score);end
        before=rng;
        [rule,value,metrics]=mlpc_calibrate(train,score,y);
        assert(isequal(before,rng));
        prior=mean(train,1)+.01;prior=prior/mean(prior);
        best=-Inf;
        for alpha=[0 .2 .4]
            for base=[2:20 22 24 26]/40
                h=bsxfun(@ge,score,base*prior.^alpha);
                if force
                    for row=1:n
                        if ~any(h(row,:))
                            [~,j]=max(score(row,:));h(row,j)=true;
                        end
                    end
                end
                z=mlpc_metrics(y,score,h);
                quality=z.acc+z.macro+z.micro;
                if quality>best
                    best=quality;selected=z;a=alpha;b=base;
                end
            end
        end
        assert(rule.alpha==a&&rule.base==b&&isequaln(selected,metrics));
        assert(abs(value-(best+selected.auc)/4)<1e-12);
    end
end
% Compare the large sparse channel path to the dense Gram calculation.
d=5000;r=20;s=3;n=11;
m=struct('n',n,'d',d,'A',randn(8,r)/sqrt(r),'B',randn(n+1,s),...
    'C',sprandn(d,r*s,.02),'neighbors',randn(n,6),'opt',struct('mode','joint'));
x=sprandn(8,d,.01);q=randn(8,6);q(1,:)=0;
[p,w]=mlpc_predict(m,x,q);m.C=full(m.C);
[z,u]=mlpc_predict(m,x,q);
assert(max(abs(p(:)-z(:)))<1e-9&&max(abs(w.Bquery(:)-u.Bquery(:)))<1e-9);
assert(isequal(w.indices,u.indices)&&all(w.local(1,:)==0));
disp('PASS batched thresholds, singleton fallback and sparse Weber geometry.');
end
