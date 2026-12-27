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
fast = isfield(model.options,'cache') && model.options.cache;
if fast
    % Limit the n-by-k-by-r work arrays independently of the cosine matrix.
    batch = min(batch,max(1,floor(1e6/(k*numel(g)))));
end
for first = 1:batch:n
    rows = first:min(n,first+batch-1);
    S = ones(numel(rows),N);
    for v = 1:V
        den = tenorm{v}(rows)*trnorm{v}';
        den(den==0) = Inf;
        S = S.*(full(X{v}(rows,:)*model.views{v}')./den);
    end
    [s,index] = sort(S,2,'descend');
    if fast
        ids = index(:,1:k);
        w = max(0,s(:,1:k));
        total = sum(w,2); total(total==0) = 1;
        w = bsxfun(@rdivide,w,total);
        [local(rows,:),steps] = batch_weber(B,ids,w,R);
        if nargout>1
            details.neighbors(rows,:) = ids;
            details.weights(rows,:) = w;
            details.iterations(rows) = steps;
        end
        continue
    end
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

function [M,steps] = batch_weber(B,ids,w,R)
% Independent stopping for every row, including zero-mass and vertex hits.
% Keep the original scalar solver for the non-cached reference path.
[n,k] = size(ids); r = size(B,2);
P = reshape(B(ids(:),:),n,k,r);
W = reshape(B(ids(:),:)*R,n,k,r);
M = reshape(sum(bsxfun(@times,P,w),2),n,r);
scale = max(realmin,max(sqrt(sum(W.^2,3)),[],2));
active = any(w,2);steps = zeros(n,1);
if k<=10
    for j = 1:k
        I = find(active & w(:,j)>0);
        if isempty(I), continue; end
        E = bsxfun(@minus,W(I,:,:),W(I,j,:));
        d = sqrt(sum(E.^2,3));
        hit = bsxfun(@le,d,1e-12*scale(I));
        d(hit) = Inf;
        force = reshape(sum(bsxfun(@times,E,w(I,:)./d),2),numel(I),r);
        stop = all(hit,2) | sqrt(sum(force.^2,2))<=sum(w(I,:).*hit,2)+1e-12;
        J = I(stop);
        if ~isempty(J)
            M(J,:) = B(ids(J,j),:);
            active(J) = false;
        end
    end
end
for it = 1:200
    I = find(active); if isempty(I), break; end
    steps(I) = it;
    E = bsxfun(@minus,W(I,:,:),reshape(M(I,:)*R,numel(I),1,r));
    d = sqrt(sum(E.^2,3));
    hit = bsxfun(@le,d,1e-12*scale(I));
    d(hit) = Inf;
    a = w(I,:)./d;
    G = reshape(sum(bsxfun(@times,E,a),2),numel(I),r);
    force = sqrt(sum(G.^2,2)); mass = sum(w(I,:).*hit,2);
    moving = force>mass+1e-12;
    active(I(~moving)) = false;
    J = I(moving); if isempty(J), break; end
    a = a(moving,:);
    target = reshape(sum(bsxfun(@times,P(J,:,:),a),2),numel(J),r);
    target = bsxfun(@rdivide,target,sum(a,2));
    change = bsxfun(@times,target-M(J,:),1-mass(moving)./force(moving));
    M(J,:) = M(J,:)+change;
    active(J) = sqrt(sum((change*R).^2,2))>1e-10*scale(J);
end
end
