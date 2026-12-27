function run_v7(out,names,blocks,splits)
%RUN_V7 One fit per 60/20/20 split. No prediction cache is needed to run.
% For the five unchanged models the established V6 runner is reused.
if nargin<1,out=fullfile('rerun','v7');end
if nargin<2,names={'birds','emotions','genbase','medical','yeast','rcv1s2'};end
if nargin<3,blocks={'main','extra','fresh','v4','v5','v6','v7'};end
if nargin<4,splits=1:5;end
if ischar(names),names={names};end
if ischar(blocks),blocks={blocks};end
other=names(~strcmp(names,'medical'));
if ~isempty(other),run_v6(out,other,blocks,splits);end
if ~any(strcmp(names,'medical')),return;end
root=fileparts(fileparts(mfilename('fullpath')));
folder=fullfile(out,'predictions');if ~exist(folder,'dir'),mkdir(folder);end
d=load(fullfile(root,'data','medical.mat'),'X','Y');
state=rng;guard=onCleanup(@()rng(state)); %#ok<NASGU>
for key=reshape(blocks,1,[])
    block=key{1};
    for j=reshape(splits,1,[])
        [I,J,T]=v4_split('medical',j,block,size(d.X,1));
        t=cputime;
        [p,h,prev]=mlpc_train_v7('medical',d.X(I,:),d.Y(I,:),d.X(J,:),d.Y(J,:),16+j);
        fitTime=cputime-t;
        t=cputime;
        [S,H,parts,old]=predict_v7(p,d.X(T,:));
        predictTime=cputime-t;
        assert(norm(S-parts.globalScores-parts.local-parts.offset,'fro')<1e-8);
        objective=h.objective;
        assert(all(isfinite(objective)) && all(diff(objective)<=1e-10*max(1,objective(1))));
        core={p.model.A,p.model.B,p.model.C};
        occ=cellfun(@(u)full(sum(u~=0,2)),core,'UniformOutput',false);
        widths=cellfun(@(u)size(u,2),core);
        within=1-cellfun(@sum,occ)./max(1,widths.*cellfun(@nnz,occ));
        assert(all(within>=[.75 2/3 .75]-1e-12));
        rule=p.rule;recipe=p.recipe;quality=p.quality;
        extra=struct('validation',h.scores,'previousValidation',h.previousScores,...
            'previous',old,'previousRule',prev.rule,'count',p.count);
        off=p;off.model.opt.mode='global';
        extra.globalOnly=predict_v7(off,d.X(T,:));
        scores=mlpc_metrics(d.Y(T,:),S,H);
        tag=sprintf('medical_%s_%d',block,j);
        save(fullfile(folder,[tag '.mat']),'I','J','T','S','H','rule','scores','extra','widths','occ',...
            'within','quality','fitTime','predictTime','recipe','objective','-v7');
        fprintf('%s  %.5f %.5f %.5f %.5f %.5f  CPU %.2f+%.2f s\n',tag,...
            scores.acc,scores.auc,scores.macro,scores.micro,scores.auc_label,fitTime,predictTime);
    end
end
end
