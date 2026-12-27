function test_terms_v3()
%TEST_TERMS_V3 Verify link smoothing, missing tokens and frozen inference.
P=mlpc_term_prior();[a,b]=find(P,1);[c,d]=find(P,1,'last');
X=sparse([1 2],[a a],[1 1],4,size(P,1));Y=zeros(4,size(P,2));
Y(1,b)=1;Y(4,b)=1;
p=mlpc_terms_fit(X,Y);
assert(abs(p.words(a,b)-2/3)<1e-14 && p.words(c,d)==1);
assert(nnz(p.words)==nnz(P)&&isequal(spones(p.words),P));
Q=sparse(1,c,1,2,size(X,2));raw=zeros(2,size(Y,2));raw(:,b)=.5;
[S,H]=mlpc_terms_infer(p,Q,raw);
assert(isempty(H)&&abs(S(1,d)-(.1-.03*.5))<1e-14);
assert(abs(S(2,b)-(.5-.03*.5/sqrt(3)))<1e-14);
p.rule=struct('threshold',.05*ones(1,size(Y,2)),'atleastone',true);
[one,h]=mlpc_terms_infer(p,Q(1,:),raw(1,:));
assert(isequal(one,S(1,:))&&h(d)&&h(b));
disp('PASS lexical smoothing, cold token and single-query scoring.');
end
