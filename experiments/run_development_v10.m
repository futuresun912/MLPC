function run_development_v10(out,names,splits)
%RUN_DEVELOPMENT_V10 Full six-dataset refit diagnostic, separate from III.
% Run run_v7 on the v10 partitions first. No use of test metrics to choose
% between original and refitted scores. Save every outcome separately.
if nargin<1,out=fullfile('rerun','v10');end
if nargin<2,names={'birds','emotions','genbase','medical','yeast','rcv1s2'};end
if nargin<3,splits=1:5;end
root=fileparts(fileparts(mfilename('fullpath')));
folder=fullfile(out,'development');if ~exist(folder,'dir'),mkdir(folder);end
for ds=names
    name=ds{1};d=load(fullfile(root,'data',[name '.mat']),'X','Y');
    for j=splits
        [I,J,T]=v4_split(name,j,'v10',size(d.X,1));D=[I;J];
        tag=sprintf('%s_v10_%d.mat',name,j);
        z=load(fullfile(out,'predictions',tag),'I','J','rule','recipe');
        assert(isequal(z.I,I)&&isequal(z.J,J));
        if ismember(name,{'yeast','rcv1s2'})
            p=z;
        else
            p=mlpc_train_v7(name,d.X(I,:),d.Y(I,:),d.X(J,:),d.Y(J,:),16+j);
            assert(isequal(p.rule,z.rule)&&strcmp(p.recipe,z.recipe));
        end
        q=refit_v10(name,d.X(D,:),d.Y(D,:),p,16+j);
        assert(isequal(q.rule,p.rule)&&q.model.n==numel(D));
        rule=q.rule;recipe=q.recipe;
        [S,H]=predict_v7(q,d.X(T,:));
        core={q.model.A,q.model.B,q.model.C};
        occ=cellfun(@(u)full(sum(u~=0,2)),core,'UniformOutput',false);
        widths=cellfun(@(u)size(u,2),core);
        within=1-cellfun(@sum,occ)./max(1,widths.*cellfun(@nnz,occ));
        assert(all(within>=[.75 2/3 .75]-1e-12));
        save(fullfile(folder,tag),'D','T','S','H','rule','recipe','occ','widths','within','-v7');
        fprintf('Development %s\n',tag);clear p q core
    end
end
end
