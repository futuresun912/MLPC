function run_v4(out,names,blocks,splits)
%RUN_V4 Generate per-fit V4 evidence. Does not read any old predictions.
% Follow with python tools/audit_v4.py --directory rerun/v4.
if nargin<1,out=fullfile('rerun','v4');end
if nargin<2,names={'birds','emotions','genbase','medical','yeast','rcv1s2','genbase_control'};end
if nargin<3,blocks={'main','extra','fresh','v4'};end
if nargin<4,splits=1:5;end
root=fileparts(fileparts(mfilename('fullpath')));
folder=fullfile(out,'predictions');if ~exist(folder,'dir'),mkdir(folder);end
if ischar(names),names={names};end
if ischar(blocks),blocks={blocks};end
names=reshape(names,1,[]);blocks=reshape(blocks,1,[]);splits=reshape(splits,1,[]);
prior=rng;restore=onCleanup(@()rng(prior)); %#ok<NASGU>
for key=names
    name=key{1};ds=name;
    if strcmp(ds,'genbase_control'),ds='genbase';end
    assert(ismember(ds,{'birds','emotions','genbase','medical','yeast','rcv1s2'}));
    data=load(fullfile(root,'data',[ds '.mat']),'X','Y');
    for group=blocks
        block=group{1};
        for j=splits
            [I,J,T]=v4_split(ds,j,block,size(data.X,1));
            X=data.X(I,:);Y=data.Y(I,:);Q=data.X(J,:);V=data.Y(J,:);
            [p,h,extra,fitTime]=train_one(name,X,Y,Q,V,16+j);
            test=data.X(T,:);
            t=cputime;[S,H,parts]=predict_v4(p,test);predictTime=cputime-t;
            assert(norm(S-parts.globalScores-parts.local-parts.offset,'fro')<1e-8);
            if strcmp(p.recipe,'local4')
                extra=controls(extra,p,test,j);
                extra.personal=parts.personal;extra.adjustment=parts.sharedAdjustment;
                objective=h.fit.objective;
            else
                objective=h.objective;
            end
            assert(all(isfinite(objective)) && all(diff(objective)<=1e-10*max(1,objective(1))));
            core={p.model.A,p.model.B,p.model.C};
            occ=cellfun(@(u)full(sum(u~=0,2)),core,'UniformOutput',false);
            widths=cellfun(@(u)size(u,2),core);
            within=1-cellfun(@sum,occ)./max(1,widths.*cellfun(@nnz,occ));
            assert(all(within>=[.75 2/3 .75]-1e-12));
            rule=p.rule;recipe=p.recipe;quality=p.quality;
            if isfield(extra,'before')
                if strcmp(p.recipe,'tail4')
                    extra.before.S=mlpc_rank_infer(p,test);
                else
                    extra.before.S=mlpc_rank_infer(extra.before.model,test);
                    extra.before=rmfield(extra.before,'model');
                end
            end
            scores=mlpc_metrics(data.Y(T,:),S,H);
            tag=sprintf('%s_%s_%d',name,block,j);
            save(fullfile(folder,[tag '.mat']),'I','J','T','S','H','rule','scores','extra','widths','occ',...
                'within','quality','fitTime','predictTime','recipe','objective','-v7');
            fprintf('%s  %.5f %.5f %.5f %.5f %.5f  CPU %.2f+%.2f s\n',tag,...
                scores.acc,scores.auc,scores.macro,scores.micro,scores.auc_label,fitTime,predictTime);
            clear p h parts extra core S H
        end
    end
end
end

function [p,h,e,elapsed]=train_one(name,X,Y,Q,V,seed)
t=cputime;e=struct();
if ismember(name,{'birds','emotions','genbase_control'})
    ds=name;if strcmp(name,'genbase_control'),ds='genbase';end
    [anchor,~,grid]=mlpc_v4_anchor(ds,X,Y,Q,V,seed);
    e.anchorTime=cputime-t;
    [p,h]=mlpc_local_v4(anchor,X,Y,Q,V);p.recipe='local4';elapsed=cputime-t;
    e.anchor=anchor;e.grid=grid;e.gain=p.local_gain;
    e.choice=h.choice;e.log=h.log;e.validation=h.scores;
    t=cputime;e.old=mlpc_residual_train(anchor,X,Y,Q,V);
    e.oldTime=cputime-t+e.anchorTime;
    % Independent local-only control with the same base shortlist.
    plan=mlpc_shortlist(ds);best=-Inf;
    for k=1:size(plan,1)
        a=plan(k,:);
        opt=struct('map',a(1),'warm_lambda',a(2),'lambda1',a(3),'lambda2',a(4),...
            'max_iter',a(5),'local_scale',a(6),'cold',logical(a(7)),...
            'seed',seed,'gamma',a(9),'mode','local');
        tmp=mlpc_sparse_train(X,Y,Q,V,opt);
        if tmp.quality>best,best=tmp.quality;e.local=tmp;end
    end
else
    [p,h]=mlpc_train_v4(name,X,Y,Q,V,seed);elapsed=cputime-t;
    if strcmp(name,'medical')
        e.before.rule=h.rank_rule;e.choice=h.choice;e.log=h.log;
    elseif strcmp(name,'yeast')
        t=cputime;plan=rank_shortlist_v3(name,'joint',seed);
        e.before.model=mlpc_rank_train(X,Y,Q,V,plan);
        e.before.rule=e.before.model.rule;e.oldTime=cputime-t;
    else
        e.unchanged=true;
    end
end
end

function e=controls(e,p,test,j)
for k={'anchor','local','old'}
    q=e.(k{1});e.(k{1})=struct('rule',q.rule,'S',mlpc_sparse_infer(q,test));
end
rng(20270+j,'twister');n=p.model.n;
e.shuffled=zeros([size(e.anchor.S) 20]);
if p.local_gain==0
    e.shuffled=repmat(e.anchor.S,1,1,20);
else
    tmp=p;
    for i=1:20
        tmp.model.B(1:n,:)=p.model.B(randperm(n),:);
        e.shuffled(:,:,i)=mlpc_local_v4_infer(tmp,test);
    end
end
end
