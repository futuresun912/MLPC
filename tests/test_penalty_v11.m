function test_penalty_v11()
%TEST_PENALTY_V11 First-pass stopping, validation isolation and exhaustion.
state=rng;restore=onCleanup(@()rng(state)); %#ok<NASGU>
rng(1,'twister');
X=randn(220,14);Y=double(rand(220,6)>.65);
Q=randn(21,14);V=double(rand(21,6)>.55);
check(X,Y,Q,V,'p22');
% A three-label A cannot have 75% zeros and a nonzero in every row.
% This makes a single anchor sufficient, even with a different RNG.
check(sparse(X(1:40,:)>.6),Y(1:40,1:3),sparse(Q>.6),V(:,1:3),'p22');
check(X(1:30,:),Y(1:30,:),Q,V,'ridge');
disp('PASS V11 first feasible penalty, anchor fallback and validation isolation.');
end

function check(X,Y,Q,V,arm)
before=rng;
[p,h,q]=mlpc_penalty_v11(X,Y,Q,V,arm,17);
[b,z]=mlpc_penalty_v11(X,Y,Q,1-V,arm,17);
[blank,training]=mlpc_penalty_v11(X,Y,[],[],arm,17);
assert(isequal(before,rng)&&isequal(p.model,b.model)&&isempty(blank));
assert(numel(z)==numel(h)&&numel(training)==numel(h));
grid=[1 1.25 .8 1.125 8/9 1.5 2/3 2 .5];
if size(Y,2)<4,grid=1;end
assert(isequal([h.ratio],grid(1:numel(h))) && q.index==1);
for j=1:numel(h)
    assert(isequal(h(j).occ,z(j).occ,training(j).occ));
    assert(isequal(h(j).objective,z(j).objective,training(j).objective));
    assert(isequal(h(j).validation,z(j).validation)&&isempty(training(j).validation));
    assert(h(j).feasible==(all(h(j).empty==0)&&all(h(j).z>=[.75 2/3 .75]-1e-12)));
end
assert(~any([h(1:end-1).feasible]));
if h(end).feasible
    assert(p.index==numel(h)&&p.feasible);
else
    assert(numel(h)==numel(grid)&&isequal(p,q)&&~p.feasible);
end
if size(Y,2)==3,assert(~p.feasible&&numel(h)==1);end
[p0,h0]=mlpc_penalty_v10(X,Y,Q,V,arm,17,h(p.index).ratio);
assert(isequal(p0.model,p.model)&&isequal(h0,h(p.index)));
[S,H]=mlpc_infer(p,Q);
assert(isequal(S,h0.validation)&&isequal(H,mlpc_decide(S,h0.rule)));
end
