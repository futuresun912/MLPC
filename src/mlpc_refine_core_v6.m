function [q,info]=mlpc_refine_core_v6(m,X,Y)
%MLPC_REFINE_CORE_V6 Optional small-problem ridge refit in prediction space.
% Keep A, B and the admissible C pattern. Minimize residual sum of squares
% plus lambda times the sum of squared effective individual coefficients,
% with a small isotropic stabilizer. Work by feature mask because proximal
% updates can remove individual entries from an initially shared mask.
% This diagnostic is separate from the exclusive-penalty optimization.
[n,d]=size(X);mask=m.C~=0;
assert(size(m.C,1)==d && size(m.B,1)==n+1 && isequal(size(Y),[n size(m.A,1)]));
edge=find(any(mask,1));r=size(m.A,2);s=size(m.B,2);
assert(~isempty(edge) && size(m.C,2)==r*s);
[ia,ib]=ind2sub([r s],edge);
U=m.A(:,ia);V=m.B(1:n,ib)+m.B(end,ib);
% G is the Gram of the active coefficient maps before feature expansion.
G=(U'*U).*(V'*V);
delta=1e-7*max(eps,trace(G)/numel(edge));
[patterns,~,group]=unique(mask(:,edge),'rows');
k=size(patterns,1);R=cell(1,k);cols=R;rows=R;init=R;
for j=1:k
    rows{j}=find(group==j);cols{j}=find(patterns(j,:));
    J=cols{j};
    R{j}=chol(G(J,J)+delta*eye(numel(J)));
    init{j}=reshape(m.C(rows{j},edge(J))*R{j}',[],1);
end
blocks=cell(n,k);target=cell(n,1);
for i=1:n
    H=U.*V(i,:);
    basis=orth(H);P=basis'*H;
    for j=1:k
        blocks{i,j}=kron(P(:,cols{j})/R{j},X(i,rows{j}));
    end
    target{i}=basis'*Y(i,:)';
end
D=cell2mat(blocks);b=vertcat(target{:});
assert(~isempty(b)&&all(isfinite(D(:)))&&all(isfinite(b)));
% Scale from the mean squared design row norm after whitening.
K=D*D';lambda=trace(K)/size(K,1);
assert(lambda>0 && isfinite(lambda));
z=D'*((K+lambda*eye(size(K)))\b);
loss=@(w)sum((D*w-b).^2)+lambda*sum(w.^2);
q=m;offset=0;
for j=1:k
    width=numel(init{j});
    if width>0
        w=reshape(z(offset+(1:width)),numel(rows{j}),[]);
        q.C(rows{j},edge(cols{j}))=w/R{j}';
    end
    offset=offset+width;
end
info=struct('lambda',lambda,'delta',delta,'objective',[loss(vertcat(init{:}));loss(z)],'n_iter',1);
assert(info.objective(2)<=info.objective(1)*(1+1e-9));
assert(~any(q.C(~mask))&&all(isfinite(q.C(:))));
end
