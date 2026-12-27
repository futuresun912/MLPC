function test_mvmlpc()
%TEST_MVMLPC Deterministic tiny checks of the implicit multiview algebra.
state = rng; restore = onCleanup(@() rng(state)); %#ok<NASGU>
rng(81,'twister');
n = 17; L = 3; r = [2 3 2 2]; d = [2 3 2];
X = {randn(n,2),sparse(rand(n,3)),randn(n,2)};
Y = double(rand(n,L)>.55);
Q = {randn(5,2),rand(5,3),randn(5,2)};
options = struct('rank',r,'maxIter',35,'tol',1e-8, ...
    'lambda1',.01,'lambda2',.01,'seed',23,'k',5);
before = rng;
[m,h] = mvmlpc_fit(X,Y,options);
after = rng;
assert(isequal(before,after),'Fit changed the caller RNG.');
assert(all(isfinite(h.objective)) && all(diff(h.objective)<=1e-10));
assert(h.objective(end)<h.objective(1));
assert(isequal(m.dimensions,d));
assert(m.parameterCount==L*r(1)+dot(d,r(1:end-1).*r(2:end))+(n+1)*r(end));
assert(m.denseParameterCount==L*prod(d)*(n+1));
F = m.cores; B = F{end}(1:n,:); g = F{end}(end,:);
% Independent, dense tensor-product reference. Use only for tiny tests.
P = zeros(L*prod(d),r(end)); x = zeros(n,prod(d)); q = zeros(5,prod(d));
for k = 1:d(3)
    for j = 1:d(2)
        for i = 1:d(1)
            col = sub2ind(d,i,j,k);
            id = (col-1)*L+(1:L);
            P(id,:) = F{1}*reshape(F{2}(i,:),r(1),r(2))* ...
                reshape(F{3}(j,:),r(2),r(3))*reshape(F{4}(k,:),r(3),r(4));
            x(:,col) = X{1}(:,i).*X{2}(:,j).*X{3}(:,k);
            q(:,col) = Q{1}(:,i).*Q{2}(:,j).*Q{3}(:,k);
        end
    end
end
check(m.metric,P'*P);
train = zeros(n,L);
for i = 1:n
    W = reshape(P*(B(i,:)+g)',L,[]);
    train(i,:) = x(i,:)*W';
end
loss = mvmlpc_loss(X,Y,F,r);
check(loss,norm(train-Y,'fro')^2);
pen = cellfun(@(z) sum(sum(abs(z),2).^2),F);
check(h.objective(end),loss+options.lambda2*(pen(1)+pen(end))+options.lambda1*sum(pen(2:end-1)));
% Check all smooth derivatives independently with central differences.
random = cellfun(@(z) .3*randn(size(z)),F,'UniformOutput',false);
[~,grad] = mvmlpc_loss(X,Y,random,r);
for j = 1:numel(F)
    v = randn(size(F{j})); t = 1e-6;
    plus = random; plus{j} = plus{j}+t*v;
    minus = random; minus{j} = minus{j}-t*v;
    fd = (mvmlpc_loss(X,Y,plus,r)-mvmlpc_loss(X,Y,minus,r))/(2*t);
    check(fd,sum(sum(v.*grad{j})),1e-6);
end
[s,a] = mvmlpc_predict(m,Q);
check(s,a.localScores+a.globalScores);
sim = (q*x')./(sqrt(sum(q.^2,2))*sqrt(sum(x.^2,2))');
[sim,index] = sort(sim,2,'descend');
assert(isequal(a.neighbors,index(:,1:options.k)));
for t = 1:size(q,1)
    w = max(0,sim(t,1:options.k));
    if any(w), w = w/sum(w); end
    check(a.weights(t,:),w);
    b = a.coefficients(t,:);
    W = reshape(P*(b+g)',L,[]);
    check(s(t,:),q(t,:)*W');
    local = B(a.neighbors(t,:),:);
    % Distances here use actual L x prod(Dv) matrices, not the Gram trick.
    cost = @(c) w*sqrt(sum((bsxfun(@minus,local,c)*P').^2,2));
    assert(cost(b)<=cost(w*local)+1e-10);
end
m.options.k = 1;
[~,a] = mvmlpc_predict(m,Q);
check(a.coefficients,bsxfun(@times,B(index(:,1),:),sim(:,1)>0));
% Singleton ranks, a single query and a zero vector exercise edge cases.
m = mvmlpc_fit(X(1),Y(:,1),struct('rank',[1 1],'maxIter',5));
[s,a] = mvmlpc_predict(m,{[0 0]});
check(s,0); check(a.weights,zeros(1,5));
% Constant features give equal cosine weights. In one dimension the Weber
% solution is the ordinary median, including coincident samples.
m.views = {ones(5,2)};
m.cores{end} = [1;2;2;5;100;9];
m.cores{1} = 1; m.cores{2} = [1;0]; m.metric = 1;
[s,a] = mvmlpc_predict(m,{[1 1;-1 -1]});
check(a.coefficients,[2;0]); check(s,[11;-9]);
fprintf('PASS MVMLPC: training objective %.6g -> %.6g, gradients, TT, cosine, Weber, singleton.\n', ...
    h.objective(1),h.objective(end));
end

function check(actual,expected,tol)
if nargin<3, tol = 1e-9; end
assert(isequal(size(actual),size(expected)));
assert(norm(actual(:)-expected(:))<=tol*max(1,norm(expected(:))));
end
