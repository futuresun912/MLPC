function [rows,patterns]=run_recovery_v6(csvfile,seeds,stress,layout,sweeps,postfit)
%RUN_RECOVERY_V6 Estimate edge evidence using robust group scales.
% Retain V5 endpoint estimators and disjoint sample groups. Rank the
% group strengths with squared mean absolute responses on normalized
% features to limit the impact of isolated large responses. The common
% group must serve multiple regimes. Weight its evidence by 1.5, reserve
% one edge for every direction active in this group and protect local
% routes with a large share of the estimated signal.
% Development on 19301:19330 used estimated activity, exchangeable group
% scores and short exclusive pilots. New paired evaluation uses 23501:23510.
% The default 50-sweep cap limits adaptation to one noisy observation
% per individual. Pass 250 as the last argument to match the V5 cap.
if nargin<6,postfit=[];end
if nargin<5,sweeps=50;end
if nargin<1,csvfile='';end
if nargin<2,seeds=1:5;end
if nargin<3,stress=false;end
if nargin<4,layout='figure';end
[rows,patterns]=run_recovery_v4(csvfile,seeds,stress,layout,false,@allocate,true,sweeps,postfit);
end

function count=allocate(power,occupancy,base,columns,budget)
power(:,base)=1.5*power(:,base);
power=bsxfun(@rdivide,power,max(eps,sum(power,2)));
need=occupancy>.4 & power>0;
need(need(:,base),:)=false;
need(:,base)=occupancy(:,base)>.4;
count=double((need | power>.45) & power>0);
cap=repmat(sum(columns,2)',size(power,1),1);
assert(sum(count(:))<=budget);
% The unreserved budget goes to the strongest estimated groups.
for t=sum(count(:))+1:budget
    score=power;
    score(count>=cap)=-Inf;
    [value,id]=max(score(:));
    if value<=0,break;end
    count(id)=count(id)+1;
end
end
