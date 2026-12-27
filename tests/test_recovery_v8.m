function test_recovery_v8()
%TEST_RECOVERY_V8 Check permutation references, support and nested paths.
% Tiny direct enumeration includes an inactive A and B column.
t=struct('A',diag([1 0]),'B',[0 0 0;1 1 0;0 0 0],'C',[1 0 0 1 1 0]);
m=struct('A',eye(2),'B',[1 1 0;1 1 0;0 0 1],'C',[1 1 0 1 0 1]);
row=struct('seed',1,'panel',2,'penalty','exclusive','C_support_f1',4/7);
q=diagnose_recovery_v8(row,struct('truth',t,'aligned',m));
assert(q.C_exposed_f1==1 && q.truth_exposed==1/3 && q.fit_exposed==1/4);
orders=perms(1:3);scores=zeros(size(orders,1),1);
for k=1:size(orders,1)
    z=reshape(m.C,2,3);
    scores(k)=2*nnz(reshape(z(:,orders(k,:)),1,[]) & t.C)/7;
end
assert(abs(q.B_permuted_f1-mean(scores))<1e-12);
assert(abs(q.B_group_permuted_f1-mean(scores(orders(:,3)==3)))<1e-12);
prior=rng;
[r,p]=run_recovery_v8('',37721,true);
test_recovery_v7(r,p);
[~,small]=run_recovery_v8('',37721,false,'figure',5);
a=run_recovery_v8('',37721,false,'figure',5,false);
assert(isequal(prior,rng) && any([a.objective_start]~=[r(1:4).objective_start]));
for j=1:4
    assert(isequal(small(j).objective,p(j).objective(1:numel(small(j).objective))));
end
d=diagnose_recovery_v8(r,p);
assert(isequal(d(1:4),d(5:8)));
assert(all([d(1:2).truth_exposed]==1) && all([d(3:4).truth_exposed]==17/32));
fprintf('PASS V8 paired C exposure, permutation references, budget and iteration tests.\n');
end
