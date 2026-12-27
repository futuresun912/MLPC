function test_recovery_v9()
%TEST_RECOVERY_V9 Compare support ambiguity with exact small examples.
% Two groups of interchangeable B support columns. Both the overlap of
% A directions and cancellation of a common row affect design rank.
m=struct('A',[1 0 1;0 1 1],'B',[1 2 0 0;1 -1 1 1;0 0 1 1;0 0 -1 2],...
    'C',repmat([1 1 0 0 1 0 1 0 0 0 0 1],4,1));
t=m;t.C=repmat([0 1 0 1 0 0 0 1 0 1 1 1],4,1);
row=struct('seed',1,'panel',1,'penalty','exclusive',...
    'C_support_f1',2*nnz(m.C&t.C)/(nnz(t.C)+nnz(m.C)));
q=diagnose_recovery_v9(row,struct('truth',t,'aligned',m));
orders=[1 2 3 4;2 1 3 4;1 2 4 3;2 1 4 3];
scores=zeros(4,1);
for k=1:4
    z=reshape(m.C,4,3,4);
    scores(k)=2*nnz(reshape(z(:,:,orders(k,:)),4,[]) & t.C)/(nnz(t.C)+nnz(m.C));
end
assert(std(scores,1)>0);
assert(abs(q.B_group_permuted_f1-mean(scores))<1e-12);
assert(abs(q.B_group_permuted_sd-std(scores,1))<1e-12);
assert(abs(q.B_group_lift-scores(1)+mean(scores))<1e-12);
X=[eye(3) ones(3,1)];
D=bsxfun(@plus,m.B(1:3,:),m.B(end,:));
mask=reshape(any(m.C,1),3,4);
[a,b]=find(mask);e=numel(a);
design=[];
for k=1:3
    design=[design;kron(bsxfun(@times,m.A(:,a),D(k,b)),X(k,:))]; %#ok<AGROW>
end
assert(q.candidate_edges==e && q.candidate_parameters==4*e && q.candidate_rank==rank(design));
removed=0;
for j=1:e
    reduced=design;
    reduced(:,4*(j-1)+(1:4))=[];
    removed=removed+(rank(reduced)==rank(design));
end
assert(removed>0 && removed<e && q.redundant_edges==removed);
prior=rng;
[r,p]=run_recovery_v9('',45987,true,'figure',5);
test_recovery_v7(r,p);
u=run_recovery_v9('',45987,false,'figure',5,0);
assert(isequal(prior,rng) && any([u.objective_start]~=[r(1:4).objective_start]));
d=diagnose_recovery_v9(r,p);
assert(isequal(d(1:4),d(5:8)));
assert(all([d(1:2).truth_exposed]==1) && all([d(3:4).truth_exposed]==17/32));
fprintf('PASS V9 ambiguity, rank, paired controls and coverage tests.\n');
end
