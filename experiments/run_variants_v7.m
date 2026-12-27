function run_variants_v7(out,names,splits,block)
%RUN_VARIANTS_V7 Matched Table IV variants on one five-split block.
% Keep validation search space, seeds and representation fixed. Compare
% each penalty separately. The p=q=2 rows must match V7 Table III.
% Use 'v8', 'v9', 'v10' or 'v11' to repeat on five additional splits per block.
% Their filenames include the block identifier.
if nargin<1,out=fullfile('rerun','v7');end
if nargin<2,names={'birds','emotions','genbase'};end
if nargin<3,splits=1:5;end
if nargin<4,block='v7';end
assert(ismember(block,{'v7','v8','v9','v10','v11'}));
if ischar(names),names={names};end
folder=fullfile(out,'variants');if ~exist(folder,'dir'),mkdir(folder);end
root=fileparts(fileparts(mfilename('fullpath')));
for key=reshape(names,1,[])
    name=key{1};assert(ismember(name,{'birds','emotions','genbase'}));
    prefix=name;
    if ~strcmp(block,'v7'),prefix=[name '_' block];end
    d=load(fullfile(root,'data',[name '.mat']),'X','Y');
    for j=reshape(splits,1,[])
        [I,J,T]=v4_split(name,j,block,size(d.X,1));
        X=d.X(I,:);Y=d.Y(I,:);Q=d.X(J,:);V=d.Y(J,:);
        for pq=[2 2;2 1;1 2;1 1]'
            if strcmp(name,'genbase')
                plan=rank_shortlist_v3(name,'joint',16+j);
                for k=1:numel(plan)
                    plan{k}.p=pq(1);plan{k}.q=pq(2);
                end
                [p,h]=mlpc_rank_train(X,Y,Q,V,plan);p.recipe='rank';
                localObjective=[];
            else
                [anchor,h]=mlpc_v4_anchor(name,X,Y,Q,V,16+j,pq);
                [p,l]=mlpc_local_v4(anchor,X,Y,Q,V);p.recipe='local4';
                localObjective=l.fit.objective;
            end
            assert(p.model.opt.p==pq(1)&&p.model.opt.q==pq(2));
            objective=h.objective;rule=p.rule;
            assert(all(diff(objective)<=1e-9*max(1,objective(1))));
            if ~isempty(localObjective),assert(all(diff(localObjective)<=1e-9));end
            core={p.model.A,p.model.B,p.model.C};
            occ=cellfun(@(u)full(sum(u~=0,2)),core,'UniformOutput',false);
            widths=cellfun(@(u)size(u,2),core);
            within=1-cellfun(@sum,occ)./max(1,widths.*cellfun(@nnz,occ));
            assert(all(within>=[.75 2/3 .75]-1e-12));
            [S,H]=predict_v7(p,d.X(T,:));
            scores=mlpc_metrics(d.Y(T,:),S,H);
            tag=sprintf('%s_p%d%d_%d',prefix,pq(1),pq(2),j);
            save(fullfile(folder,[tag '.mat']),'I','J','T','S','H','rule','scores','objective',...
                'localObjective','within','occ','widths','pq','-v7');
            fprintf('Fitted %s\n',tag);
        end
    end
end
end
