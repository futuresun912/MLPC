function [rows,patterns]=run_recovery_v7(csvfile,seeds,stress,layout,sweeps,marginal,postfit)
%RUN_RECOVERY_V7 Allocate C edges by groupwise residual evidence.
% Keep V6 endpoint initialization and the same 50-sweep restricted ESTF
% optimization. A latent response can share labels with other directions.
% Estimate its unexplained signal within each learned sample group by
% regressing on just those overlapping directions, then use the residual
% scale to rank candidate groups. The marginal signal still determines
% minimum coverage. Increase the initial dual ridge scale from .25 to 1.
% Development uses seeds 31601:31640 only. The ten new evaluation seeds
% are 32901:32910. The fit never sees a true factor or an alignment.
% Set marginal=true for an ablation that omits only conditioning.
% Optional postfit runs on training observations before audit and alignment.
if nargin<7,postfit=[];end
if nargin<6,marginal=false;end
if nargin<1,csvfile='';end
if nargin<2,seeds=1:5;end
if nargin<3,stress=false;end
if nargin<4,layout='figure';end
if nargin<5,sweeps=50;end
allocate=@conditional;
if marginal
    allocate=@(power,occupancy,base,columns,budget) ...
        rank_groups(power,power,occupancy,base,columns,budget);
end
[rows,patterns]=run_recovery_v4(csvfile,seeds,stress,layout,false,allocate,true,sweeps,postfit,1);
end

function count=conditional(power,occupancy,base,columns,budget,A,Z,cluster)
% The overlap graph uses the estimated support before ESTF refinement.
L=double(A~=0);
neighbors=(L'*L>0) & ~eye(size(L,2));
residual=power;
for j=1:size(power,2)
    U=Z(cluster(1:end-1)==j,:);
    for h=find(power(:,j)>0)'
        V=U(:,neighbors(h,:));
        if isempty(V),continue;end
        % Regularize on a per-sample scale after RMS normalization.
        V=bsxfun(@rdivide,V,max(.02,sqrt(mean(V.^2,1))));
        t=U(:,h);
        e=t-V*((V'*V+.1*size(V,1)*eye(size(V,2)))\(V'*t));
        residual(h,j)=mean(abs(e))^2;
    end
end
count=rank_groups(power,residual,occupancy,base,columns,budget);
end

function count=rank_groups(power,residual,occupancy,base,columns,budget)
% The group containing the global component reaches every individual.
% Reserve routes using marginal evidence, which remains informative
% even if the responses of overlapping directions are nearly collinear.
power(:,base)=2.5*power(:,base);
power=bsxfun(@rdivide,power,max(eps,sum(power,2)));
need=occupancy>.4 & power>0;
need(need(:,base),:)=false;
need(:,base)=occupancy(:,base)>.4;
count=double((need | power>.5) & power>.04);
assert(sum(count(:))<=budget);
% Rank the remaining routes by their fraction of residual evidence.
residual(:,base)=2.5*residual(:,base);
score=bsxfun(@rdivide,residual,max(eps,sum(residual,2)));
cap=repmat(sum(columns,2)',size(power,1),1);
for t=sum(count(:))+1:budget
    score(count>=cap)=-Inf;
    [value,id]=max(score(:));
    if value<=0,break;end
    count(id)=count(id)+1;
end
end
