function [rows,patterns]=run_recovery_v3(csvfile,seeds,stress,order_free,layout,opt)
%RUN_RECOVERY_V3 Recover C using sample-group evidence, preserving the
% label and sample subspace estimator and objective of run_sparse_recovery.
%   setup_mlpc
%   r=run_recovery_v3('results/v3/recovery.csv',1:5);
%   r=run_recovery_v3('results/v3/recovery_stress.csv',501:505,true);
%   r=run_recovery_v3('results/v3/recovery_ordered.csv',1:5,false,false);
%
% Use the ordering-independent estimator by default. The final call tests
% the influence of assuming adjacent labels/samples can share support.
% Both versions retain the V2 assumption that different feature slices
% have the same edge mask and assume known sparsity budgets. Seed range
% 2101:2110 was used for pilot development. The estimator gets no true
% masks or boundaries. Alignment to truth is performed only for scoring.
% The occupancy thresholds (.13, .20 and .40), power floor (.01), shared
% weight (2) and ridge factor (.8) are simulation heuristics fixed after
% pilot work. They are independent of the real-data training code.
% Calling reproduce_recovery_v3 also compares a perturbed layout and checks
% order invariance. Read probe_rel_rmse alongside C_support_f1. Better
% localization need not imply a more accurate coefficient function.
% The optional struct exposes initialization parameters for V4. By
% default V3 keeps the original sample initializer, common route weight,
% undiminished edge scores and ridge scale.
if nargin<6
    opt=struct('sample',[],'common',2,'discount',false,'ridge',.8);
end
if nargin<1,csvfile='';end
if nargin<2,seeds=1:5;end
if nargin<3,stress=false;end
if nargin<4,order_free=true;end
if nargin<5,layout='figure';end
if ~isfield(opt,'sweeps'),opt.sweeps=250;end
if ~isfield(opt,'postfit'),opt.postfit=[];end
edge=@(X,H,B,cluster,A)edge_groups(X,H,B,cluster,opt,A);
[rows,patterns]=run_sparse_recovery(csvfile,seeds,layout,stress,order_free,edge,opt.sample,opt.sweeps,opt.postfit);
end

function C=edge_groups(X,H,B,cluster,opt,A)
% Each learned sample cluster uses a disjoint set of latent channels.
% Inside a cluster, independent observations rarely identify individual
% columns. Allocate extra edges at the GROUP level using relative second
% moments. Optionally discount additional edges after the second.
[n,d]=size(X); r=size(H,2); s=size(B,2);
g=max(cluster); base=cluster(end); budget=floor(r*s/4);
Z=bsxfun(@rdivide,H,max(eps,sqrt(sum(X.^2,2))));
power=zeros(r,g); occupancy=zeros(r,g); columns=false(g,s);
for j=1:g
    idx=cluster(1:n)==j;
    columns(j,:)=any(B(cluster==j,:),1);
    if ~any(idx),continue;end
    if isfield(opt,'robust') && opt.robust
        % V6 measures scale using a first absolute moment before squaring.
        power(:,j)=mean(abs(Z(idx,:)),1)'.^2;
    else
        power(:,j)=mean(Z(idx,:).^2,1)';
    end
    occupancy(:,j)=mean(abs(Z(idx,:))>.13,1)';
end
assert(all(sum(columns,1)<=1),'Expected disjoint sample groups.');
% Ignore directions with energy near the noise floor in every cluster.
% The common route has both cluster-specific and shared contributions.
power(max(power,[],2)<=.01,:)=0;
power(occupancy<.20)=0;
if isfield(opt,'allocate') && ~isempty(opt.allocate)
    if nargin(opt.allocate)==8
        count=opt.allocate(power,occupancy,base,columns,budget,A,Z,cluster);
    else
        count=opt.allocate(power,occupancy,base,columns,budget);
    end
    assert(isequal(size(count),[r g]) && all(count(:)>=0 & count(:)==fix(count(:))));
    assert(sum(count(:))<=budget && all(all(bsxfun(@le,count,sum(columns,2)'))));
else
    power(:,base)=opt.common*power(:,base);
    power=bsxfun(@rdivide,power,max(eps,sum(power,2)));
    % A common edge can explain responses anywhere. For directions that
    % do not require it, protect each independently active local route.
    need=occupancy>.4;
    need(need(:,base),:)=false;
    need(:,base)=occupancy(:,base)>.4;
    need=need & power>0;
    count=double(need);
    cap=repmat(sum(columns,2)',r,1);
    assert(sum(count(:))<=budget);
    for t=sum(count(:))+1:budget
        score=power;
        if opt.discount, score=score./max(1,count); end
        score(count>=cap)=-Inf;
        [value,id]=max(score(:));
        if value<=0,break;end
        count(id)=count(id)+1;
    end
end
% Resolve partly filled groups by normalized correlations with the
% design of each candidate channel, without using latent column order.
D=bsxfun(@plus,B(1:n,:),B(end,:)); M=false(r,s);
for i=1:r
    for j=find(count(i,:)>0)
        J=find(columns(j,:)); W=D(:,J);
        corr=X'*bsxfun(@times,W,H(:,i));
        scale=sum(bsxfun(@times,W.^2,sum(X.^2,2)),1);
        [~,ix]=sort(sum(corr.^2,1)./max(scale,eps),'descend');
        M(i,J(ix(1:count(i,j))))=true;
    end
end
% A dual ridge solve per response direction initializes the selected edges.
% Avoid the d-by-d normal equations and any explicit Kronecker matrix.
C=zeros(d,r,s); G=X*X';
for i=find(any(M,2))'
    J=M(i,:); F=D(:,J); K=G.*(F*F');
    coeff=(K+max(eps,opt.ridge*mean(diag(K)))*eye(n))\H(:,i);
    C(:,i,J)=reshape(X'*bsxfun(@times,F,coeff),d,1,[]);
end
C=reshape(C,d,r*s);
end
