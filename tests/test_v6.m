function test_v6()
%TEST_V6 Verify co-occurrence evidence, isolation, and packed prediction.
test_tail_seen_v6
test_yeast_v6
old=rng;restore=onCleanup(@()rng(old)); %#ok<NASGU>
rng(980,'twister');X=sparse(rand(68,53)<.1);Y=double(rand(68,8)<.31);
Y(:,1)=1;Y(:,5:end)=0;Y(1,5)=1;Y(2:3,6)=1;
Q=sparse(rand(33,53)<.15);V=double(rand(33,8)<.28);
T=sparse(rand(258,53)<.1);T(4,:)=0;
state=rng;[p,h,prev]=mlpc_train_v6('medical',X,Y,Q,V);
u=mlpc_train_v6('medical',X,Y,Q,V);
assert(isequal(state,rng)&&isequal(u,p));
assert(isequal(h.scores,predict_v6(p,Q))&&isequal(prev.model,p.model));
v=mlpc_train_v6('medical',X,Y,Q,1-V);
assert(isequal(v.tail,p.tail)&&isequal(v.excess,p.excess)&&isequal(v.index,p.index));
assert(~isfield(p,'lexicon'));
[S,H,parts,base]=mlpc_tail_v6_infer(p,T);
assert(norm(S-parts.offset-parts.globalScores-parts.local,'fro')<1e-10);
assert(isequal(S(:,7),S(:,8)) && all(isfinite(S(:))));
assert(isequal(mlpc_decide(S,p.rule),H));
% Recompute unseen-label ranking one row at a time, including an empty row.
df=full(sum(X,1));idf=(df>0)./(df+.5).^.3;
Z=full(X).*idf;Z=Z./max(eps,sqrt(sum(Z.^2,2)));
for i=[1 4 32 256 257 258]
    x=full(T(i,:));f=x.*idf;
    [m,j]=max(Z*(f/max(eps,norm(f)))');
    mult=1+max(0,sum(Y(j,:))-1)*m^3/(.01+m^3);
    r=sqrt(.1+sum(x./(df+1)))/mult;
    strength=sqrt(.05+max([0 base(i,1:6)]))*(.05+max(x*p.excess))^.65;
    assert(abs(r/(r+strength)/(size(X,1)+2)-S(i,end))<1e-12);
end
infer=compile_v6(p);
[a,b]=infer(T);
assert(max(abs(a(:)-S(:)))<1e-10 && isequal(b,H));
stream=compile_v6(p,true);A=stream(T);
assert(max(abs(A(258,:)-stream(T(258,:))))<1e-10);
% The extra lexical arm rejects arbitrary feature and label order dimensions.
failed=false;
try
    mlpc_lexicon_v6(p,h,X,Y,Q,V);
catch err
    failed=strcmp(err.identifier,'MLPC:terms');
end
assert(failed);
disp('PASS V6 sparse inference, per-row novelty, empty queries and lexical isolation.');
end
