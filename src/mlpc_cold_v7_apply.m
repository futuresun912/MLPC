function S=mlpc_cold_v7_apply(p,X,S)
%MLPC_COLD_V7_APPLY Correct V6 novelty odds with cardinality and term coverage.
cold=p.count==0;
if ~any(cold)||all(cold)||isempty(S),return;end
c=p.cold7;B=sparse(X~=0);N=size(X,1);
U=spdiags(1./max(eps,sqrt(full(sum(B,2)))),0,N,N)*B;
z=zeros(N,1);
for a=1:256:N
    J=a:min(a+255,N);
    z(J)=full(U(J,:)*c.index').^2*c.alpha;
end
% A single familiar class can explain only a fraction of the evidence.
seen=find(~cold);[~,top]=max(S(:,seen),[],2);e=full(B*c.tokens);
coverage=(.01+e(sub2ind(size(e),(1:N)',reshape(seen(top),[],1))))./(.01+full(B*c.best));
adj=(.05+max(0,z)).^.75./coverage.^.25;
s=S(:,find(cold,1))*(p.model.n+2);
s=(s.*adj)./(1-s+s.*adj);
S(:,cold)=repmat(s/(p.model.n+2),1,nnz(cold));
end
