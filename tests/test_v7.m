function test_v7()
%TEST_V7 Verify frequency bands, paired V6 scores and training isolation.
test_cold_v7
old=rng;restore=onCleanup(@()rng(old)); %#ok<NASGU>
rng(719,'twister');X=sparse(rand(65,41)<.13);Y=double(rand(65,8)<.37);
Y(:,5:8)=0;Y(2,5)=1;Y(4:5,6)=1;Y(:,1)=1;
Q=sparse(rand(31,41)<.18);V=double(rand(31,8)<.27);
T=sparse(rand(257,41)<.17);T(9,:)=0;
state=rng;[p,h,prev]=mlpc_train_v7('medical',X,Y,Q,V);
assert(isequal(state,rng)&&isequal(p.model,prev.model)&&~isfield(p,'lexicon'));
assert(isequal(h.scores,predict_v7(p,Q)));
u=mlpc_train_v7('medical',X,Y,Q,1-V);
assert(isequal(p.cold7,u.cold7)&&isequal(p.readout,u.readout));
[S,H,parts,b]=predict_v7(p,T);
[B,~,~,R]=mlpc_tail_v6_infer(prev,T);
assert(isequal(b,B)&&isequal(S(:,7),S(:,8))&&isequal(mlpc_decide(S,p.rule),H));
assert(max(max(abs(S-parts.offset-parts.globalScores-parts.local)))<1e-10);
f=full(sum(X,1))';n=sum(Y,1);C=full(X'*Y);
L=max(0,log((.1+C)./(.1+f*n/size(X,1))));
A=full(max(0,C-f*n/size(X,1))./sqrt((1+f)*((1+n).*max(1,n))));
for i=[1 9 256 257]
    x=full(T(i,:));len=max(1,sum(x));conf=max([0 R(i,1:6)]);
    for j=1:6
        if n(j)<=2
            w=C(:,j).*L(:,j)./((f+.1).^.3*(n(j)+1)^.7);
            w=w./(.1+10*max(A,[],2)).^.25;
            z=x*w/sqrt(len)*10*(.1+sum(x./(1+f')))/len/(1+conf);
            expected=R(i,j)+max(0,.1-R(i,j))*z/(.01+z);
        else
            w=C(:,j).*L(:,j).^2./((f+.1).^.15*(n(j)+1)^.85);
            z=x*w/sqrt(len)/(.3+conf);
            a=R(i,j)+max(0,.3-R(i,j))*z/(.15+z);
            expected=a/(1+6*max(0,1-max(0,a)/.3));
        end
        assert(abs(S(i,j)-expected)<1e-10);
    end
end
infer=compile_v7(p);[s,t]=infer(T);
assert(max(abs(s(:)-S(:)))<1e-10 && isequal(H,t));
singleRow=compile_v7(p,true);q=singleRow(T);assert(norm(q(257,:)-singleRow(T(257,:)))<1e-10);
assert(isempty(infer(T([],:))));
disp('PASS V7 paired scores, frequency corrections, validation isolation and compiled inference.');
end
