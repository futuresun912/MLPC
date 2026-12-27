function [rows,patterns] = run_sparse_recovery(csvfile,seeds,layout,stress,order_free,edge_estimator,sample_estimator,sweeps,postfit)
%RUN_SPARSE_RECOVERY Budget-constrained ESTF on the two synthetic regimes.
%   setup_mlpc; rows=run_sparse_recovery('results/v2/recovery.csv',1:5);
%   [rows,patterns]=run_sparse_recovery('',101:105,'nominal');
%   rows=run_sparse_recovery('results/v2/recovery_stress.csv',501:505,'figure',true);
%   The optional stress mode evaluates both original and permuted order
%   on the same observations and reverses both permutations before scoring.
%   rows=run_sparse_recovery('results/v2/order_free.csv',501:505,'figure',true,true);
%   The optional fifth argument removes the positional prior. Labels
%   occupy a union of low-rank subspaces, estimated by consensus over
%   spans of up to three directions. Neighboring subspaces are inferred
%   by principal angles. Sample inactivity is ranked pointwise, with no
%   window restriction, and clustering uses unsmoothed response profiles.
%   All other constraints, penalties and the audit protocol are retained.
%   Here "order" records the input order. Equal sample or label energy
%   can produce ambiguous canonical sort order. This is a paired test
%   of the same five datasets under different permutations.
%
% The optional sample_estimator(X,Y,H,nb,s,seed,cluster) callback can
% override the sample initializer in order-free studies. It receives
% observed inputs, estimated responses, the inactivity budget, sample
% rank, seed and a handle to the default clustering routine.
% The optional edge_estimator(X,H,B,cluster) callback may replace the
% initial C estimate. A five-input estimator receives the fitted A as
% its last argument. It receives only training observations and learned
% components. The experiment never passes true factors to this callback.
%
% Additional assumptions for this experiment, separate from the paper fit:
%   * Use the published row sparsities and within-active-row budgets as
%     constraints. Among active rows the aggregate nonzero fractions for
%     A, B and C are capped at 25%, 1/3 and 25%, respectively.
%     B includes its global row, which is kept. X,Y determine the masks.
%   * The noise sd is 0.1. By default, nearby rows may share support. Label
%     blocks may share factors, inactive sample rows occupy one contiguous
%     window and different sample clusters use disjoint latent channels.
%     The feature slices share an edge mask. Row order is informative.
%     The estimator sees no true boundaries, coefficients or assignments.
%   * Freeze the learned masks and minimize Eq. 14 within this restricted
%     set with up to 250 sweeps. The ridge control has the same initial
%     estimates, constraints, stopping tolerance and iteration budget.
%     Count agreement alone follows from the constraints. Both support
%     metrics and the matched control are needed to interpret recovery.
%   * Ordered pilot development used seeds 101:103 and the order-free
%     pilot used 801. The default comparison uses seeds 1:5. Both order
%     diagnostics use seeds 501:505 and retain all fits.
%
% *_within_zero excludes fully inactive groups. *_inactive_f1 scores
% membership in the set of zero rows, undefined if the true set is empty.
% See run_synthetic for permutation alignment, probe error and limitations.
% The eighth argument caps sweeps. The optional postfit callback receives
% only the training function, inputs, responses and fitting options. Its
% output stages are evaluated independently by run_synthetic after fitting.
if nargin<9,postfit=[];end
if nargin<8,sweeps=250;end
assert(isscalar(sweeps)&&sweeps==floor(sweeps)&&sweeps>=1&&sweeps<=250);
if nargin<1, csvfile=''; end
if nargin<2, seeds=1:5; end
if nargin<3, layout='figure'; end
if nargin<4, stress=false; end
if nargin<5, order_free=false; end
if nargin<6 || isempty(edge_estimator), edge_estimator=@learn_edges; end
if nargin<7, sample_estimator=[]; end
assert(isempty(sample_estimator)||order_free,'Sample estimator requires order-free fitting.');
if order_free
    trainer=@(X,Y,o)fit_unordered(X,Y,o,edge_estimator,sample_estimator);
else
    trainer=@(X,Y,o)fit_constrained(X,Y,o,false,edge_estimator,[]);
end
if sweeps<250
    original=trainer;
    trainer=@(X,Y,o)original(X,Y,setfield(o,'max_iter',sweeps)); %#ok<SFLD>
end
if ~isempty(postfit)
    assert(~stress,'Use the paired refit on the original ordering.');
    source=trainer;
    trainer=@(X,Y,o)postfit(source,X,Y,o);
end
[rows,patterns]=run_synthetic('',seeds,layout,trainer);
if stress
    shuffle=@(X,Y,o)fit_permuted(X,Y,o,trainer);
    [scrambled,other]=run_synthetic('',seeds,layout,shuffle);
    [rows.order]=deal('ordered');
    [scrambled.order]=deal('permuted');
    rows=[rows scrambled]; patterns=[patterns other];
end
for i=1:numel(rows)
    for key={'A','B','C'}
        k=key{1};
        z=patterns(i).aligned.(k);
        truth=patterns(i).truth.(k);
        inactive=~any(z,2); target=~any(truth,2);
        rows(i).([k '_within_zero'])=1-nnz(z)/(nnz(~inactive)*size(z,2));
        f=NaN;
        if any(target), f=2*nnz(target & inactive)/(nnz(target)+nnz(inactive)); end
        rows(i).([k '_inactive_f1'])=f;
    end
end
if ~isempty(csvfile)
    folder=fileparts(csvfile);
    if ~isempty(folder) && ~isfolder(folder), mkdir(folder); end
    [fid,msg]=fopen(csvfile,'w'); if fid<0, error('MLPC:write','%s',msg); end
    cleanup=onCleanup(@()fclose(fid)); %#ok<NASGU>
    fields=fieldnames(rows);
    fprintf(fid,'%s\n',strjoin(fields',','));
    for i=1:numel(rows)
        values=struct2cell(rows(i));
        fprintf(fid,'%d,%s,%d,%s',values{1:4});
        for j=5:numel(values)
            if ischar(values{j}), fprintf(fid,',%s',values{j});
            else, fprintf(fid,',%.12g',values{j}); end
        end
        fprintf(fid,'\n');
    end
end
end

function [m,h]=fit_permuted(X,Y,o,trainer)
% Draw both permutations from a separate reproducible stream, shared
% across both penalties and panels of the same seed. Leave B(end,:) fixed.
prior=rng; restore=onCleanup(@()rng(prior)); %#ok<NASGU>
rng(mod(double(o.seed)+104729,2^32),'twister');
sample=randperm(size(X,1)); label=randperm(size(Y,2));
[m,h]=trainer(X(sample,:),Y(sample,label),o);
m.A(label,:)=m.A;
m.B(sample,:)=m.B(1:end-1,:);
end

function [m,h]=fit_unordered(X,Y,o,edge_estimator,sample_estimator)
% Canonicalize observations before drawing local initial values. Sorting
% fixes the numerical and RNG order only; proximity is never used.
[~,samples]=sort(sum(X.^2,2),'descend');
Y=Y(samples,:); X=X(samples,:);
[~,labels]=sort(sum(Y.^2,1),'descend');
[m,h]=fit_constrained(X,Y(:,labels),o,true,edge_estimator,sample_estimator);
m.A(labels,:)=m.A; m.B(samples,:)=m.B(1:end-1,:);
end

function [m,h]=fit_constrained(X,Y,o,order_free,edge_estimator,sample_estimator)
% Both trainers receive only the observations and the experiment settings.
% lambda identifies the published panel for ridge, which always has p=q=2.
grouped=o.lambda1==1e-8;
n=size(X,1); l=size(Y,2); r=o.r1; s=o.r2;
na=round(l*.40*grouped); nb=round((n+1)*.20*grouped);
width=ceil(r/4);
if order_free
    % Canonicalization sorted by decreasing observed label energy.
    active=(1:l)'<=l-na;
    blocks=subspaces(Y,active,width,r);
    [A,H]=learn_loadings(Y,active,r,width,blocks);
else
    active=label_activity(Y,na);
    [A,H]=learn_loadings(Y,active,r,width);
end
if isempty(sample_estimator)
    [B,clusters]=learn_samples(X,Y,H,nb,s,o.seed,order_free);
else
    [B,clusters]=sample_estimator(X,Y,H,nb,s,o.seed,@learn_samples);
end
if nargin(edge_estimator)==5
    C=edge_estimator(X,H,B,clusters,A);
else
    C=edge_estimator(X,H,B,clusters);
end
o.max_iter=min(o.max_iter,250);
[m,h]=refine(X,Y,A,B,C,o);
end

function active=label_activity(Y,na)
% Minimize total log energy of excluded labels, plus a change penalty to
% avoid isolated exclusions. The state keeps the exact exclusion count.
l=size(Y,2); active=true(l,1);
if na==0, return; end
power=log(eps+sum(Y.^2,1));
cost=inf(l,na+1,2); previous=zeros(l,na+1,2);
cost(1,1,1)=0; cost(1,2,2)=power(1);
for i=2:l
    for off=0:1
        for j=off:min(na,i)
            v=reshape(cost(i-1,j-off+1,:),1,2);
            [best,prev]=min(v+log(l)*([0 1]~=off));
            cost(i,j+1,1+off)=best+off*power(i);
            previous(i,j+1,1+off)=prev;
        end
    end
end
[~,state]=min(reshape(cost(l,na+1,:),1,2));
for i=l:-1:1
    active(i)=state==1;
    state=previous(i,na+1,state);
    na=na-double(~active(i));
end
end

function groups=subspaces(Y,active,k,r)
% Denoise columns jointly before looking for overlapping low-dimensional
% response spaces. Each atom belongs to its best consensus group. No true
% number, membership, size or adjacency of label blocks enters this step.
n=size(Y,1); ids=find(active)'; sigma=.1;
[U,S,~]=svd(Y(:,ids),'econ');
d=min(r,max(1,nnz(diag(S)>sigma*(sqrt(n)+sqrt(numel(ids))+2))));
Z=U(:,1:d)'*Y;
cutoff=(sigma*(sqrt(d)+3))^2;
groups={}; bases={}; ranks=[];
while ~isempty(ids)
    if numel(ids)<=k
        hit=true(size(ids)); dim=min(k,numel(ids));
    else
        [hit,dim]=consensus(Z(:,ids),k,cutoff);
    end
    if nnz(hit)<=dim && ~isempty(groups)
        % Unexplained singletons go to the closest existing subspace.
        dist=inf(numel(groups),numel(ids));
        for j=1:numel(groups)
            residual=Z(:,ids)-bases{j}*(bases{j}'*Z(:,ids));
            dist(j,:)=sum(residual.^2,1);
        end
        [~,which]=min(dist,[],1);
        for j=1:numel(groups), groups{j}=[groups{j},ids(which==j)]; end
        break
    end
    for t=1:3
        [B,~,~]=svd(Z(:,ids(hit)),'econ');
        B=B(:,1:min(dim,size(B,2)));
        residual=Z(:,ids)-B*(B'*Z(:,ids));
        next=sum(residual.^2,1)<cutoff;
        if isequal(next,hit) || nnz(next)<dim, break; end
        hit=next;
    end
    groups{end+1}=ids(hit); bases{end+1}=B; %#ok<AGROW>
    ranks(end+1)=dim; ids(hit)=[]; %#ok<AGROW>
end
% Compare adjacent-space candidates by maximum canonical correlation.
% Maximize the sum of adjacent affinities over short paths.
p=numel(groups);
if p<3 || p>7, return; end
aff=zeros(p,p);
for i=1:p
    [B,~,~]=svd(Z(:,groups{i}),'econ');
    bases{i}=B(:,1:min(ranks(i),size(B,2)));
    for j=1:i-1
        aff(j,i)=norm(bases{j}'*bases{i},2);
        aff(i,j)=aff(j,i);
    end
end
paths=perms(1:p);
scores=sum(aff(sub2ind([p p],paths(:,1:end-1),paths(:,2:end))),2);
[~,best]=max(scores);
groups=groups(paths(best,:));
end

function [hit,dim]=consensus(Z,k,cutoff)
% Score all singleton, pair and triple spans by inlier count and fit.
% For each pair the extension by *all* possible third vectors uses one
% Gram matrix. Small dimensional cost favors genuine lower-rank groups.
m=size(Z,2); best=-Inf; hit=false(1,m); dim=1;
for i=1:m
    u=Z(:,i)/max(eps,norm(Z(:,i)));
    R=Z-u*(u'*Z);
    for j=i:m
        if j==i
            W=R; base=1;
        else
            if norm(R(:,j))<sqrt(cutoff), continue; end
            v=R(:,j)/norm(R(:,j)); W=R-v*(v'*R); base=2;
        end
        err=sum(W.^2,1);
        candidates=err; widths=base;
        if base<k
            valid=find(err>cutoff);
            if ~isempty(valid)
                proj=bsxfun(@rdivide,(W(:,valid)'*W).^2,err(valid)');
                candidates=[candidates;max(0,bsxfun(@minus,err,proj))];
                widths=[base;repmat(base+1,numel(valid),1)];
            end
        end
        quality=sum(max(0,1-.25*candidates/cutoff).*(candidates<cutoff),2)-1.8*widths;
        [value,at]=max(quality);
        if value>best
            best=value; hit=candidates(at,:)<cutoff; dim=widths(at);
        end
    end
end
end

function [A,H]=learn_loadings(Y,active,r,k,blocks)
% Either estimate contiguous blocks or use inferred subspace memberships.
n=size(Y,1); l=size(Y,2);
if nargin<5, blocks=ordered_blocks(Y,active,k); end
% Limit the number of blocks if noise creates tiny fragments.
while numel(blocks)*(k-1)+1>r
    cost=zeros(1,numel(blocks)-1);
    for j=1:numel(cost)
        sv=svd(Y(:,[blocks{j},blocks{j+1}]),'econ');
        cost(j)=sum(sv(k+1:end).^2);
    end
    [~,j]=min(cost); blocks{j}=[blocks{j},blocks{j+1}]; blocks(j+1)=[];
end
% Identify shared latent responses via principal angles of adjacent spaces.
p=numel(blocks); U=cell(1,p); links=zeros(1,p-1); joint=zeros(n,p-1);
for j=1:p
    [u,~,~]=svd(Y(:,blocks{j}),'econ');
    U{j}=u(:,1:min(size(u,2),k));
    if j>1
        [u,s,v]=svd(U{j-1}'*U{j},'econ');
        links(j-1)=s(1);
        joint(:,j-1)=(U{j-1}*u(:,1)+U{j}*v(:,1))/2;
    end
end
[~,idx]=sort(links,'descend');
shared=zeros(1,p-1); count=max(0,p*k-r);
shared(idx(1:count))=1:count;
H=zeros(n,r); H(:,1:count)=joint(:,idx(1:count));
A=zeros(l,r); last=count;
for j=1:p
    ix=blocks{j}; pair=shared(intersect(j-1:j,1:p-1)); pair=pair(pair>0);
    W=Y(:,ix);
    if ~isempty(pair), W=W-H(:,pair)*(H(:,pair)\W); end
    [U,~,~]=svd(W,'econ');
    new=last+(1:min(size(U,2),k-numel(pair)));
    last=last+numel(new);
    H(:,new)=U(:,1:numel(new)); cols=[pair new];
    A(ix,cols)=(H(:,cols)\Y(:,ix))';
end
% Remove the least costly entries to satisfy the aggregate label budget,
% always leaving one direction in each active row. Refit the retained basis.
[~,best]=max(abs(A),[],2);
protected=sub2ind(size(A),(1:l)',best);
impact=abs(A); impact(protected)=Inf; impact(A==0)=Inf;
[~,ix]=sort(impact(:)); excess=nnz(A)-floor(nnz(active)*r/4);
A(ix(1:max(0,excess)))=0;
mask=A~=0;
for t=1:20
    H=Y*pinv(A');
    for i=find(active)'
        j=mask(i,:);
        A(i,j)=(H(:,j)\Y(:,i))';
    end
    A=bsxfun(@rdivide,A,max(sqrt(sum(A.^2,1)),eps));
end
H=Y*pinv(A');
H(:,~any(A,1))=0;
end

function blocks=ordered_blocks(Y,active,k)
% Require independent directions to clear the published Gaussian noise floor.
n=size(Y,1); l=size(Y,2); blocks={}; i=1;
while i<=l
    if ~active(i), i=i+1; continue; end
    j=i;
    while j<l && active(j+1)
        W=Y(:,i:j+1);
        if size(W,2)>k
            sv=svd(W,'econ');
            if sv(k+1)>.1*(sqrt(n)+sqrt(size(W,2))+2), break; end
        end
        j=j+1;
    end
    blocks{end+1}=i:j; %#ok<AGROW>
    i=j+1;
end
end

function [B,clusters]=learn_samples(X,Y,H,nb,s,seed,order_free,active)
n=size(X,1); k=floor(s/3); scale=sqrt(sum(X.^2,2));
if nargin<8, active=true(n,1); end
% Clip the activity of each response direction relative to the known
% noise scale, leaving persistent structural silence visible.
activity=min(abs(H)/.8,1);
silence=mean(1-activity,1);
profile=bsxfun(@times,activity,.05+silence);
if nb>0 && nargin<8
    % Search for a contiguous low-volume window in whitened label space.
    Z=bsxfun(@rdivide,Y,max(eps,scale));
    [U,S,~]=svd(Z,'econ'); U=U(:,diag(S)>.1*(sqrt(n)+sqrt(size(Y,2))+2)/median(scale));
    energy=sum(U.^2,2)+sum(profile.^2,2);
    if order_free
        [~,weak]=sort(energy); active(weak(1:nb))=false;
    else
        [~,first]=min(conv(energy,ones(nb,1),'valid'));
        active(first:first+nb-1)=false;
    end
end
% Cluster local activity profiles. The number of regimes scales with
% the remaining sample budget. Adjacent observations stabilize the
% noisy one-observation-per-individual variance estimate.
Z=profile;
if ~order_free
    smooth=conv2(bsxfun(@times,Z,active),ones(3,1),'same');
    Z=bsxfun(@rdivide,smooth,max(1,conv(double(active),ones(3,1),'same')));
end
g=max(1,round(s*mean(active)/k));
ids=find(active); W=Z(ids,:);
% Ward's minimum variance mergers until g clusters remain.
labels=(1:numel(ids))'; sizes=ones(size(labels));
while size(W,1)>g
    sq=sum(W.^2,2);
    dist=bsxfun(@plus,sq,sq')-2*(W*W');
    dist=dist./bsxfun(@plus,1./sizes,1./sizes');
    dist(tril(true(size(dist))))=Inf;
    [~,at]=min(dist(:)); [a,b]=ind2sub(size(dist),at);
    W(a,:)=(W(a,:)*sizes(a)+W(b,:)*sizes(b))/(sizes(a)+sizes(b));
    sizes(a)=sizes(a)+sizes(b); sizes(b)=[]; W(b,:)=[];
    labels(labels==b)=a; labels(labels>b)=labels(labels>b)-1;
end
% Refine boundary samples against the unsmoothed measurements.
for t=1:3
    distances=zeros(numel(ids),g);
    for j=1:g
        center=mean(profile(ids(labels==j),:),1);
        distances(:,j)=sum(bsxfun(@minus,profile(ids,:),center).^2,2);
    end
    [~,proposed]=min(distances,[],2);
    if numel(unique(proposed))==g, labels=proposed; else, break; end
end
clusters=zeros(n+1,1); clusters(ids)=labels;
for j=1:g, W(j,:)=mean(profile(ids(labels==j),:),1); end
% The most universally present latent activity describes the shared part.
[~,common]=min(sum((bsxfun(@minus,W,min(W,[],1))).^2,2));
clusters(end)=common;
rng(seed,'twister'); B=zeros(n+1,s);
for j=1:g
    idx=clusters==j; cols=(j-1)*k+(1:k);
    B(idx,cols)=randn(nnz(idx),k);
end
B(end,B(end,:)~=0)=1;
end

function C=learn_edges(X,H,B,clusters)
[n,d]=size(X); r=size(H,2); s=size(B,2); k=floor(s/3);
% Estimate energy per group after normalizing by feature norm. The common
% channel accounts for baseline energy and the others for residual variance.
Z=bsxfun(@rdivide,H,max(eps,sqrt(sum(X.^2,2))));
g=max(clusters); base=clusters(end);
V=zeros(r,g);
for j=1:g
    V(:,j)=mean(Z(clusters(1:n)==j,:).^2,1)';
end
common=min(V,[],2);
V=max(0,bsxfun(@minus,V,common)); V(:,base)=V(:,base)+common;
V=bsxfun(@rdivide,V,max(eps,sum(V,2)));
% Allocate shared edges by diminishing returns on explained activity.
% Each regime has k exchangeable candidates per label direction.
score=zeros(r,s); mask=false(r,s);
for j=1:g
    cols=(j-1)*k+(1:k);
    score(:,cols)=bsxfun(@rdivide,V(:,j),1:k);
end
% Only directions with energy in every regime require a common edge.
% For rare patterns, keep at least one local route per observed regime.
need=common>.01;
for j=1:g
    mask(~need & V(:,j)>.1,(j-1)*k+1)=true;
end
mask(need,(base-1)*k+1)=true;
% A never-observed direction may be structurally unidentifiable. Use
% its zero representative instead of fitting arbitrary coefficients.
score(~any(H,1),:)=-Inf;
score(mask)=-Inf;
[~,ii]=sort(score(:),'descend');
mask(ii(1:floor(r*s/4)-nnz(mask)))=true;
% Exchangeable columns within a regime are used in round-robin order.
for j=1:g
    cols=(j-1)*k+(1:k); used=0;
    for i=1:r
        count=nnz(mask(i,cols)); mask(i,cols)=false;
        mask(i,cols(1+mod(used+(0:count-1),k)))=true;
        used=used+count;
    end
end
% Per-latent dual ridge initializes coefficients on the chosen design.
% Whiten the sample design to penalize the norm of the effective mapping
% on random features, rather than over-weight a shared coefficient.
D=bsxfun(@plus,B(1:n,:),B(end,:)); C=zeros(d,r,s);
for j=find(any(H,1))
    cols=mask(j,:); F=D(:,cols);
    if isempty(F), continue; end
    F0=F/(F'*F/n+.1*eye(size(F,2)));
    K=(X*X').*(F0*F');
    coef=(K+.1*mean(diag(K))*eye(n))\H(:,j);
    C(:,j,cols)=reshape(X'*bsxfun(@times,F0,coef),d,1,[]);
end
C=reshape(C,d,r*s);
end

function [m,h]=refine(X,Y,A,B,C,o)
% Block proximal-gradient with monotone backtracking on the chosen support.
n=size(X,1); r=o.r1; s=o.r2;
Z={A,B,C}; masks={A~=0,B~=0,C~=0};
lam=[o.lambda2 o.lambda2 o.lambda1];
R=zeros(1,3);
for j=1:3, R(j)=lam(j)*mlpc_penalty(Z{j},o); end
T=X*C; D=bsxfun(@plus,B(1:n,:),B(end,:));
H=mlpc_contract(T,D,r); E=H*A'-Y;
loss=sum(E(:).^2); hist=zeros(o.max_iter+1,1); hist(1)=loss+sum(R);
steps=ones(1,3); weight=[ones(n,1);1/n];
for iter=1:o.max_iter
    for j=1:3
        w=1;
        if j==1
            G=2*E'*H;
        elseif j==2
            G=2*reshape(sum(bsxfun(@times,reshape(T,n,r,s),E*Z{1}),2),n,s);
            G=[G;sum(G,1)]; w=weight;
        else
            G=2*X'*reshape(bsxfun(@times,E*Z{1},reshape(D,n,1,s)),n,r*s);
        end
        P=bsxfun(@times,G.*masks{j},w);
        t=1.5*steps(j);
        for trial=1:45
            update=mlpc_prox(Z{j}-t*P,Z{j},t*lam(j)*w,o).*masks{j};
            if j==1
                err=H*update'-Y;
            elseif j==2
                d1=bsxfun(@plus,update(1:n,:),update(end,:));
                h1=mlpc_contract(T,d1,r); err=h1*Z{1}'-Y;
            else
                t1=X*update; h1=mlpc_contract(t1,D,r); err=h1*Z{1}'-Y;
            end
            reg=lam(j)*mlpc_penalty(update,o); v=sum(err(:).^2);
            if v+reg<=loss+R(j)
                Z{j}=update; E=err; loss=v; R(j)=reg;
                if j==2, D=d1; H=h1; elseif j==3, T=t1; H=h1; end
                break
            end
            t=t/2;
        end
        steps(j)=t;
    end
    hist(iter+1)=loss+sum(R);
    if hist(iter)-hist(iter+1)<=o.tol*max(eps,hist(iter)), break; end
end
m=struct('A',Z{1},'B',Z{2},'C',Z{3},'opt',o);
h=struct('objective',hist(1:iter+1),'n_iter',iter);
end
