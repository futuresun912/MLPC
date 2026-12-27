function run_penalty_v11(out,blocks,names,splits,arms)
%RUN_PENALTY_V11 V11 controlled search and historical (2,2) anchor replays.
% setup_mlpc; run_penalty_v11(); then python tools/audit_penalty_v11.py --directory rerun/v11
if nargin<1,out=fullfile('rerun','v11');end
if nargin<2,blocks={'v11','v10','v9'};end
if nargin<3,names={'birds','emotions','genbase'};end
if nargin<4,splits=1:5;end
if nargin<5,arms={'p22','p21','p12','p11','ridge'};end
if ischar(names),names={names};end
if ischar(blocks),blocks={blocks};end
if ischar(arms),arms={arms};end
folder=fullfile(out,'penalty');
if ~exist(folder,'dir'),mkdir(folder);end
root=fileparts(fileparts(mfilename('fullpath')));
for bk=reshape(blocks,1,[])
    block=bk{1};assert(ismember(block,{'v9','v10','v11'}));
    for key=reshape(names,1,[])
        name=key{1};assert(ismember(name,{'birds','emotions','genbase'}));
        d=load(fullfile(root,'data',[name '.mat']),'X','Y');
        for j=reshape(splits,1,[])
            [I,J,T]=v4_split(name,j,block,size(d.X,1));
            seed=16+j;
            for lab=reshape(arms,1,[])
                arm=lab{1};
                if ~strcmp(block,'v11') && ~strcmp(arm,'p22'),continue;end
                [p,h,q]=mlpc_penalty_v11(d.X(I,:),d.Y(I,:),d.X(J,:),d.Y(J,:),arm,seed);
                ix=p.index;
                assert((ix==numel(h) && p.feasible) || (ix==1 && ~any([h.feasible])));
                % Frozen anchor and policy share predictions on a first
                % pass or on exhaustion. No test targets enter either.
                [S,H,parts]=mlpc_infer(p,d.X(T,:));
                if ix==1
                    S0=S;H0=H;
                else
                    [S0,H0]=mlpc_infer(q,d.X(T,:));
                end
                % Retain the selected (2,2) cores for independent replay.
                fit=[];
                if strcmp(arm,'p22')
                    fit=struct('A',p.model.A,'B',p.model.B,'C',sparse(p.model.C),...
                        'query',parts.Bquery,'neighbors',parts.indices,'weights',parts.similarity);
                end
                file=fullfile(folder,sprintf('%s_%s_%d_%s.mat',name,block,j,arm));
                save([file '.tmp'],'I','J','T','arm','seed','ix','h','S','H','S0','H0','fit','-v7');
                movefile([file '.tmp'],file,'f');
                fprintf('%s %s %d %s %d trials feasible %d\n',block,name,j,arm,numel(h),p.feasible);
            end
        end
    end
end
end
