function run_joint_v10(out,names,blocks,splits)
%RUN_JOINT_V10 Matched kernel and weighted text transfer study for Fig. 4.
% The audit reads the held-out labels separately. This driver uses none.
% setup_mlpc; run_joint_v10()
% python tools/audit_joint_v10.py --directory rerun/v10
% Separate Genbase stress test with disjoint input groups:
% run_joint_v10(fullfile('rerun','v10'),'genbase','grouped')
% python tools/audit_grouped_joint_v10.py --directory rerun/v10
if nargin<1,out=fullfile('rerun','v10');end
if nargin<2,names={'birds','emotions','genbase'};end
if nargin<3,blocks={'v9','v10'};end
if nargin<4,splits=1:5;end
if ischar(names),names={names};end
if ischar(blocks),blocks={blocks};end
root=fileparts(fileparts(mfilename('fullpath')));
before=rng;guard=onCleanup(@()rng(before)); %#ok<NASGU>
for key=names
    name=key{1};
    assert(ismember(name,{'birds','emotions','genbase'}));
    d=load(fullfile(root,'data',[name '.mat']),'X','Y');
    for group=blocks
        block=group{1};assert(ismember(block,{'v9','v10','grouped'}));
        grouped=strcmp(block,'grouped');
        if grouped
            assert(strcmp(name,'genbase'));
            folder=fullfile(out,'joint_groups');
        else
            folder=fullfile(out,'joint');
        end
        if ~exist(folder,'dir'),mkdir(folder);end
        for j=splits
            if grouped
                [I,J,T]=grouped_joint_v10(d.X,j);
            else
                [I,J,T]=v4_split(name,j,block,size(d.X,1));
            end
            for mode={'joint','global','local'}
                arm=mode{1};
                seed=16+j;file=fullfile(folder,sprintf('%s_%s_%d_%s.mat',name,block,j,arm));
                t=cputime;
                [p,h]=mlpc_joint_v10(d.X(I,:),d.Y(I,:),d.X(J,:),d.Y(J,:),arm,seed);
                trainTime=cputime-t;
                t=cputime;[S,H,q]=mlpc_joint_v10_infer(p,d.X(T,:));queryTime=cputime-t;
                m=p.model;rule=p.rule;gain=m.personalGain;recipe=p.recipeID;
                cores={m.A,m.B,m.C};
                occ=cellfun(@(x)full(sum(x~=0,2)),cores,'UniformOutput',false);
                widths=cellfun(@(x)size(x,2),cores);
                within=1-cellfun(@sum,occ)./max(1,widths.*cellfun(@nnz,occ));
                assert(all(within>=[.75 2/3 .75]-1e-12));
                assert(all(diff(h.objective)<=1e-10*max(1,h.objective(1:end-1))));
                control=struct();
                if strcmp(arm,'joint')
                    % Reassign codes while preserving their empirical law.
                    % Drop and pooling are interventions on the fitted joint
                    % model. Each keeps its validation-calibrated rule.
                    X=d.X(T,:);[Z,~]=mlpc_joint_v10_map(X,p.features);
                    P=full(Z*m.C);A=m.A;
                    control.drop=mlpc_joint_v10_offset(p,X,q.globalScores);
                    control.pool=mlpc_joint_v10_offset(p,X,q.globalScores+q.pool);
                    control.P=P;control.A=A;
                    R=20;n=numel(T);control.orders=zeros(n,R);
                    control.scores=zeros(n,size(A,1),R);
                    rng(275000+seed,'twister');
                    for k=1:R
                        ids=randperm(n);control.orders(:,k)=ids(:);
                        L=mlpc_contract(P,q.Bquery(ids,:),size(A,2))*A';
                        control.scores(:,:,k)=mlpc_joint_v10_offset(p,X,q.globalScores+L);
                    end
                end
                save(file,'I','J','T','arm','seed','recipe','rule','gain','h','q','S','H',...
                    'occ','widths','within','control','trainTime','queryTime','-v7');
                fprintf('%s %s %d %s recipe %d gain %.4g cpu %.3f\n',name,block,j,arm,recipe,gain,trainTime+queryTime);
            end
        end
    end
end
end
