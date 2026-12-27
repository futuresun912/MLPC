function [scores,details] = mvmlpc_predict(model,X)
%MVMLPC_PREDICT Personalized scores from aligned unseen views, no test labels.
% Uses the cosine of tensor products and a Frobenius-metric Weber problem.
[X,n,d] = mv_views(X);
if ~isequal(d,model.dimensions)
    error('MVMLPC:shape','Test views must match training dimensions and order.');
end
F = model.cores; B = F{end}(1:end-1,:); g = F{end}(end,:);
N = size(B,1); V = numel(X); k = min(N,model.options.k);
% For the implicit map P from b to vec(W(b)), P'*P = model.metric.
% The coordinates b*R have exactly the distances between full local models.
[U,D] = eig((model.metric+model.metric')/2);
R = U*diag(sqrt(max(0,diag(D))));
local = zeros(n,numel(g));
if nargout>1
    details.neighbors = zeros(n,k);
    details.weights = zeros(n,k);
    details.iterations = zeros(n,1);
end
trnorm = cell(1,V); tenorm = cell(1,V);
for v = 1:V
    trnorm{v} = sqrt(full(sum(model.views{v}.^2,2)));
    tenorm{v} = sqrt(full(sum(X{v}.^2,2)));
end
batch = max(1,floor(1e6/N)); % Keep query-by-train temporary arrays small.
for first = 1:batch:n
    rows = first:min(n,first+batch-1);
    S = ones(numel(rows),N);
    for v = 1:V
        den = tenorm{v}(rows)*trnorm{v}';
        den(den==0) = Inf;
        S = S.*(full(X{v}(rows,:)*model.views{v}')./den);
    end
    [s,index] = sort(S,2,'descend');
    for j = 1:numel(rows)
        ids = index(j,1:k);
        w = max(0,s(j,1:k))';
        row = rows(j); steps = 0;
        if any(w)
            w = w/sum(w);
            [local(row,:),steps] = weber(B(ids,:),w,R);
        end
        if nargout>1
            details.neighbors(row,:) = ids;
            details.weights(row,:) = w';
            details.iterations(row) = steps;
        end
    end
end
scores = mv_contract(X,F,model.ranks,bsxfun(@plus,local,g));
if nargout>1
    details.coefficients = local;
    details.localScores = mv_contract(X,F,model.ranks,local);
    details.globalScores = mv_contract(X,F,model.ranks,repmat(g,n,1));
end
end

function [b,it] = weber(points,weights,R)
% Modified Weiszfeld iteration, including solutions at a data point.
P = points*R;
b = weights'*points;
scale = max(realmin,max(sqrt(sum(P.^2,2))));
% Near a data point, Weiszfeld can be slow. Check the exact vertex
% optimality conditions first for small neighborhoods (default k=5).
if numel(weights)<=10
    for j = 1:numel(weights)
        if weights(j)==0, continue; end
        delta = bsxfun(@minus,P,P(j,:));
        dist = sqrt(sum(delta.^2,2));
        hit = dist<=1e-12*scale;
        if all(hit), b = points(j,:); it = 0; return; end
        coeff = weights(~hit)./dist(~hit);
        if norm(coeff'*delta(~hit,:))<=sum(weights(hit))+1e-12
            b = points(j,:); it = 0; return;
        end
    end
end
for it = 1:200
    diff = bsxfun(@minus,P,b*R);
    dist = sqrt(sum(diff.^2,2));
    hit = dist <= 1e-12*scale;
    adjusted = zeros(size(weights));
    adjusted(~hit) = weights(~hit)./dist(~hit);
    force = norm(adjusted'*diff);
    mass = sum(weights(hit));
    if force<=mass+1e-12, break; end
    fraction = mass/force;
    target = (adjusted'*points)/sum(adjusted);
    update = (1-fraction)*(target-b);
    b = b+update;
    if norm(update*R)<=1e-10*scale, break; end
end
end
