function run_v5(out,names,blocks,splits)
%RUN_V5 Generate per-fit V5 evidence. Does not read any old predictions.
% Follow with python tools/audit_v5.py --directory rerun/v5.
if nargin<1,out=fullfile('rerun','v5');end
if nargin<2,names={'birds','emotions','genbase','medical','yeast','rcv1s2'};end
if nargin<3,blocks={'main','extra','fresh','v4','v5'};end
if nargin<4,splits=1:5;end
root=fileparts(fileparts(mfilename('fullpath')));
folder=fullfile(out,'predictions');if ~exist(folder,'dir'),mkdir(folder);end
if ischar(names),names={names};end
if ischar(blocks),blocks={blocks};end
names=reshape(names,1,[]);blocks=reshape(blocks,1,[]);splits=reshape(splits,1,[]);
prior=rng;restore=onCleanup(@()rng(prior)); %#ok<NASGU>
for key=names
    name=key{1};ds=name;
    assert(ismember(ds,{'birds','emotions','genbase','medical','yeast','rcv1s2'}));
    data=load(fullfile(root,'data',[ds '.mat']),'X','Y');
    for group=blocks
        block=group{1};
        for j=splits
            [I,J,T]=v4_split(ds,j,block,size(data.X,1));
            X=data.X(I,:);Y=data.Y(I,:);Q=data.X(J,:);V=data.Y(J,:);
            t=cputime;[p,h,prev]=mlpc_train_v5(name,X,Y,Q,V,16+j);fitTime=cputime-t;
            test=data.X(T,:);
            t=cputime;[S,H,parts]=predict_v5(p,test);predictTime=cputime-t;
            assert(norm(S-parts.globalScores-parts.local-parts.offset,'fro')<1e-8);
            if strcmp(p.recipe,'local4')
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
            extra=struct();
            if strcmp(name,'medical'),extra.tail=h.tail;end
            if strcmp(name,'yeast')
                prev=mlpc_train_v4(name,X,Y,Q,V,16+j);
            end
            if ~isempty(prev)
                extra.before.S=predict_v4(prev,test);
                extra.before.rule=prev.rule;
                % Ablate the query-specific TT coefficient before nonlinear offsets.
                off=p;off.model.opt.mode='global';
                extra.globalOnly=predict_v5(off,test);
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
