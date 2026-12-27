function refit_development_v6(out,names,blocks,splits)
%REFIT_DEVELOPMENT_V6 Separate deployment experiment, never part of Table III.
% Retain the rule calibrated on the original 20% validation partition.
% Use only the selected recipe and rule from a completed run_v6 record.
if nargin<1,out=fullfile('rerun','v6');end
if nargin<2,names={'medical','yeast'};end
if nargin<3,blocks={'v6','main','extra','fresh','v4','v5'};end
if nargin<4,splits=1:5;end
root=fileparts(fileparts(mfilename('fullpath')));
folder=fullfile(out,'predictions');
if ischar(names),names={names};end
if ischar(blocks),blocks={blocks};end
for key=reshape(names,1,[])
    name=key{1};assert(ismember(name,{'medical','yeast'}));
    data=load(fullfile(root,'data',[name '.mat']),'X','Y');
    for group=reshape(blocks,1,[])
        for j=reshape(splits,1,[])
            tag=sprintf('%s_%s_%d.mat',name,group{1},j);
            [I,J,T]=v4_split(name,j,group{1},size(data.X,1));D=[I;J];
            chosen=load(fullfile(folder,tag),'I','J','recipe','rule');
            assert(isequal(chosen.I,I)&&isequal(chosen.J,J));
            rule=chosen.rule;recipe=chosen.recipe;
            X=data.X(D,:);Y=data.Y(D,:);
            if strcmp(name,'yeast')
                q=mlpc_yeast_v6_fit(X,Y,16+j);
                assert(strcmp(q.recipe,recipe));
            else
                fit=@mlpc_train_v6;
                if strcmp(recipe,'tail7'),fit=@mlpc_train_v7;end
                p=fit(name,data.X(I,:),data.Y(I,:),data.X(J,:),data.Y(J,:),16+j);
                assert(strcmp(recipe,p.recipe)&&isequal(rule,p.rule));
                q=mlpc_rank_fit(X,Y,p.options);
                old=mlpc_tail_v4_terms(q,X,Y);
                q=mlpc_tail_v5_terms(q,X,Y);
                q.excess=old.tail;
                q.recipe=recipe;
                if strcmp(recipe,'tail7'),q=mlpc_tail_v7_setup(q,X,Y);end
            end
            q.rule=rule;
            if strcmp(recipe,'tail7')
                [S,H]=predict_v7(q,data.X(T,:));
            else
                [S,H]=predict_v6(q,data.X(T,:));
            end
            core={q.model.A,q.model.B,q.model.C};
            occ=cellfun(@(u)full(sum(u~=0,2)),core,'UniformOutput',false);
            widths=cellfun(@(u)size(u,2),core);
            within=1-cellfun(@sum,occ)./max(1,widths.*cellfun(@nnz,occ));
            assert(all(within>=[.75 2/3 .75]-1e-12));
            save(fullfile(folder,['refit_' tag]),'D','T','S','H','rule','recipe','occ','widths','-v7');
            fprintf('Refit %s\n',tag);
        end
    end
end
end
