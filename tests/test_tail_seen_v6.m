function test_tail_seen_v6()
%TEST_TAIL_SEEN_V6 Check rare and regular channels against direct arithmetic.
X=sparse([1 0 1 0; 0 1 1 0; 0 0 1 0; 0 1 1 0]);
Y=double([1 1 0 0; 0 1 1 0; 0 0 1 0; 0 0 1 0]);
Q=sparse([0 0 0 0; 1 0 0 1; 1 1 1 1; 1 1 0 0; 1 1 1 1]);
p=struct('model',struct('n',size(X,1)),'count',sum(Y,1));
p=mlpc_tail_v5_terms(p,X,Y);
raw=[-.1 .1 .3 .2;0 .2 .1 .5;.01 .02 .03 .8;.02 .04 .18 .04;.1 .7 .95 .5];
result=mlpc_tail_v6_seen(p,Q,raw);
for i=1:size(Q,1)
    t=find(Q(i,:));
    n=max(1,numel(t));
    r=(.1+sum(1./(1+sum(X(:,t),1))))/n;
    conf=max([0,raw(i,1:3)]);
    for j=1:4
        h=sum(p.tail(t,j))/sqrt(n);
        if j<3,h=h*5*r;else,h=h/(.6+conf);end
        value=raw(i,j)+max(0,.1-raw(i,j))*h/(.01+h);
        assert(abs(result(i,j)-value)<1e-11);
    end
    assert(max(abs(result(i,:)-mlpc_tail_v6_seen(p,Q(i,:),raw(i,:))))<1e-11);
end
assert(isequal(result(:,4),raw(:,4))&&isequal(result(1,:),raw(1,:)));
assert(isequal(result(raw>=.1),raw(raw>=.1)));
fprintf('PASS V6 rare-label mapping, cold passthrough, confidence and batch invariance.\n');
end
