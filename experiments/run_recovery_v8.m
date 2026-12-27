function [rows,patterns]=run_recovery_v8(csvfile,seeds,stress,layout,sweeps,consensus,postfit)
%RUN_RECOVERY_V8 Reliability-weighted edge selection in Fig. 3 simulations.
%   setup_mlpc; rows = run_recovery_v8('',38401:38415);
% Only X, Y, model settings and estimated factors enter training. The
% initializer inherits the order-free V4 endpoint fit, shared candidate
% mask and known budgets. Keep the V7 stopping criterion and sweep cap.
% Settings were developed on pilot draws 31601:31640, excluded from the
% benchmark. Set consensus=false to omit reliability reweighting only.
% Optional postfit uses only training observations before alignment.
if nargin<7,postfit=[];end
if nargin<1,csvfile='';end
if nargin<2,seeds=1:5;end
if nargin<3,stress=false;end
if nargin<4,layout='figure';end
if nargin<5,sweeps=50;end
if nargin<6,consensus=true;end
allocate=@(p,o,b,c,k,A,Z,g)routes(p,o,b,c,k,A,Z,g,consensus);
[rows,patterns]=run_recovery_v4(csvfile,seeds,stress,layout,false,allocate,true,sweeps,postfit,4);
end

function count=routes(power,occupancy,base,columns,budget,A,Z,cluster,consensus)
% Estimate conditional evidence in the graph of overlapping inferred
% label directions. Combine marginal and residual powers geometrically
% to avoid making strongly correlated directions compete solely on noise.
L=double(A~=0);W=L'*L;W=W-diag(diag(W));
residual=power;
for j=1:size(power,2)
    U=Z(cluster(1:end-1)==j,:);
    for h=find(power(:,j)>0)'
        V=U(:,W(h,:)>0);
        if isempty(V),continue;end
        V=bsxfun(@rdivide,V,max(.02,sqrt(mean(V.^2,1))));
        t=U(:,h);
        e=t-V*((V'*V+.1*size(V,1)*eye(size(V,2)))\(V'*t));
        residual(h,j)=mean(abs(e))^2;
    end
end
score=sqrt(power.*residual);
score(:,base)=2*score(:,base);
score=bsxfun(@rdivide,score,max(eps,sum(score,2)));
if consensus
    % Activity in other directions with overlapping labels provides
    % corroboration. Discount weak responses and highly connected nodes
    % whose energy could be explained by many competing directions.
    energy=sum(power,2);
    reliability=sqrt(energy./(.5+energy))./(2+sum(W>0,2)).^.25;
    votes=bsxfun(@rdivide,W*double(power>0),max(1,sum(W,2)));
    score=bsxfun(@times,score,reliability).*(.2+.8*votes);
end
score(:,base)=1.25*score(:,base);
% Reserve one edge per sufficiently strong occupied local group if the
% common path is absent. Additional channels have diminishing returns.
power(:,base)=2*power(:,base);
power=bsxfun(@rdivide,power,max(eps,sum(power,2)));
need=occupancy>.4 & power>0;
need(need(:,base),:)=false;
need(:,base)=occupancy(:,base)>.4;
count=double((need|power>.5) & power>.2);
assert(sum(count(:))<=budget);
cap=repmat(sum(columns,2)',size(power,1),1);
for t=sum(count(:))+1:budget
    score(count>=cap)=-Inf;
    priority=score./(1+.025*count);
    [value,id]=max(priority(:));
    if value<=0,break;end
    count(id)=count(id)+1;
end
end
