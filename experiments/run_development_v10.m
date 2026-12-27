function run_development_v10(out,names,splits,block)
%RUN_DEVELOPMENT_V10 Refit on all development rows with frozen validation choices.
% Run the corresponding benchmark first. Defaults preserve V10 reruns.
if nargin<4,block='v10';end
assert(ismember(block,{'v10','v11'}));
if nargin<1,out=fullfile('rerun',block);end
if nargin<2,names={'birds','emotions','genbase','medical','yeast','rcv1s2'};end
if nargin<3,splits=1:5;end
if ischar(names),names={names};end
folder=fullfile(out,'development');if ~exist(folder,'dir'),mkdir(folder);end
root=fileparts(fileparts(mfilename('fullpath')));
for ds=reshape(names,1,[])
    name=ds{1};d=load(fullfile(root,'data',[name '.mat']),'X','Y');
    for j=reshape(splits,1,[])
        [I,J,T]=v4_split(name,j,block,size(d.X,1));D=[I;J];
        tag=sprintf('%s_%s_%d.mat',name,block,j);
        z=load(fullfile(out,'predictions',tag),'I','J','rule','recipe');
        assert(isequal(z.I,I)&&isequal(z.J,J));
        if ismember(name,{'yeast','rcv1s2'})
            p=z;
        else
            p=mlpc_train_v7(name,d.X(I,:),d.Y(I,:),d.X(J,:),d.Y(J,:),16+j);
            assert(isequal(p.rule,z.rule)&&strcmp(p.recipe,z.recipe));
        end
        start=cputime;
        q=refit_v10(name,d.X(D,:),d.Y(D,:),p,16+j);
        fitTime=cputime-start;
        assert(isequal(q.rule,p.rule)&&q.model.n==numel(D));
        rule=q.rule;recipe=q.recipe;
        start=cputime;
        [S,H]=predict_v7(q,d.X(T,:));
        predictTime=cputime-start;
        core={q.model.A,q.model.B,q.model.C};
        occ=cellfun(@(u)full(sum(u~=0,2)),core,'UniformOutput',false);
        widths=cellfun(@(u)size(u,2),core);
        within=1-cellfun(@sum,occ)./max(1,widths.*cellfun(@nnz,occ));
        assert(all(within>=[.75 2/3 .75]-1e-12));
        save(fullfile(folder,tag),'D','T','S','H','rule','recipe','occ','widths','within','fitTime','predictTime','-v7');
        fprintf('Refit %s %.3f+%.3f\n',tag,fitTime,predictTime);clear p q core
    end
end
end
