function [rows,patterns]=run_recovery_v5(csvfile,seeds,stress,layout)
%RUN_RECOVERY_V5 Estimate local edge evidence above the shared response.
%   setup_mlpc; run_recovery_v5('rerun/v5/recovery.csv',1:5)
% Retains V4 label and sample initialization, sparsity budgets, channel
% assignment, ridge initialization, penalties and refinement. Estimated
% group power is affected by the global row even outside its own group.
% Subtract a fraction of that group's power before allocating extra edges.
% This is a variance heuristic, not identification of individual channels.
% Development used 17301:17312 with an 80-sweep cap and exclusive loss.
% Validation uses both penalties and the original 250-sweep cap.
if nargin<1,csvfile='';end
if nargin<2,seeds=1:5;end
if nargin<3,stress=false;end
if nargin<4,layout='figure';end
[rows,patterns]=run_recovery_v4(csvfile,seeds,stress,layout,false,@allocate);
end

function count=allocate(power,occupancy,base,columns,budget)
shared=power(:,base);
% Keep the common route for widespread activity and a local route when
% its power exceeds the shared background.
need=occupancy>.4;
need(need(:,base),:)=false;
need(:,base)=occupancy(:,base)>.4;
need=need | bsxfun(@gt,power,shared);
power=max(0,bsxfun(@minus,power,.4*shared));
power(:,base)=2*shared;
power=bsxfun(@rdivide,power,max(eps,sum(power,2)));
count=double(need & power>0);
cap=repmat(sum(columns,2)',size(power,1),1);
assert(sum(count(:))<=budget);
% A fractional discount interpolates between V3 and V4 concentration.
for t=sum(count(:))+1:budget
    score=power./max(1,count).^.4;
    score(count>=cap)=-Inf;
    [value,id]=max(score(:));
    if value<=0,break;end
    count(id)=count(id)+1;
end
end
