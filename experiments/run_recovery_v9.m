function [rows,patterns]=run_recovery_v9(csvfile,seeds,stress,layout,sweeps,weight,postfit)
%RUN_RECOVERY_V9 Estimate a shared sparse C mask for Fig. 3 simulations.
%   setup_mlpc; [r,p]=run_recovery_v9('',45501:45515);
% Preserve the V8 response estimates, reliability scores, 33-edge cap,
% within-group tie breaker and optimizer. Replace mandatory routes with
% a diminishing bonus for covering as yet unexplained observations.
% Developed on 41501:41520 using expected group-shuffled F1 as a proxy.
% The optional weight=0 removes the new coverage bonus, not a V8 refit.
% An optional seventh argument receives the same training-only callback
% as run_recovery_v4, for paired post-fit diagnostics.
if nargin<7,postfit=[];end
if nargin<1,csvfile='';end
if nargin<2,seeds=1:5;end
if nargin<3,stress=false;end
if nargin<4,layout='figure';end
if nargin<5,sweeps=50;end
if nargin<6,weight=.25;end
assert(isnumeric(weight)&&isscalar(weight)&&isreal(weight)&&isfinite(weight)&&weight>=0);
allocate=@(p,o,b,c,k,A,Z,g)routes(p,o,b,c,k,A,Z,g,weight);
[rows,patterns]=run_recovery_v4(csvfile,seeds,stress,layout,false,allocate,true,sweeps,postfit,4);
end

function count=routes(power,~,base,columns,budget,A,Z,cluster,weight)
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
% Activity in other directions with overlapping labels provides
% corroboration. Discount weak responses and highly connected nodes
% whose energy could be explained by many competing directions.
energy=sum(power,2);
reliability=sqrt(energy./(.5+energy))./(2+sum(W>0,2)).^.25;
votes=bsxfun(@rdivide,W*double(power>0),max(1,sum(W,2)));
score=bsxfun(@times,score,reliability).*(.2+.8*votes);
score(:,base)=1.25*score(:,base);
% For a fixed latent response, a local channel can affect only samples
% in its inferred cluster. A shared channel reaches all samples, even
% rows with no local cluster. With full row rank X a second channel
% covering the same rows adds no independent observations. Give only
% newly covered rows a bonus, weighted by normalized response energy.
n=size(Z,1);
local=zeros(size(power));
total=mean(Z.^2,1)';
for j=1:size(power,2)
    local(:,j)=sum(Z(cluster(1:n)==j,:).^2,1)'/n;
end
local(:,base)=0;
count=zeros(size(power));
cap=repmat(sum(columns,2)',size(power,1),1);
for t=1:budget
    gain=local;
    gain(:,base)=max(0,total-sum(local.*(count>0),2));
    gain(count>0)=0;
    gain(count(:,base)>0,:)=0;
    bonus=bsxfun(@rdivide,gain,max(.1,total));
    priority=score./(1+.025*count)+weight*bonus;
    priority(count>=cap | power<=0)=-Inf;
    [value,id]=max(priority(:));
    if value<=0,break;end
    count(id)=count(id)+1;
end
end
