function run_yeast_v10(out)
%RUN_YEAST_V10 Same-fit comparison on two historical blocks and one new one.
if nargin<1,out=fullfile('rerun','v10');end
folder=fullfile(out,'yeast');if ~exist(folder,'dir'),mkdir(folder);end
root=fileparts(fileparts(mfilename('fullpath')));
d=load(fullfile(root,'data','yeast.mat'),'X','Y');
for b={'v10','v9','v8'}
    block=b{1};
    for j=1:5
        [I,J,T]=v4_split('yeast',j,block,size(d.X,1));
        [p,h,old]=mlpc_yeast_v10(d.X(I,:),d.Y(I,:),d.X(J,:),d.Y(J,:),16+j);
        [S,H,base,delta]=mlpc_yeast_v10_infer(p,d.X(T,:));
        assert(isequal(p.model,old.model));
        assert(all(all(delta(:,~p.smoother.rare)==0)));
        rule=p.rule;original=old.rule;smoother=p.smoother;
        validation=h.scores;before=h.previous;
        quality=p.quality;objective=h.objective;
        core={p.model.A,p.model.B,p.model.C};
        occ=cellfun(@(u)full(sum(u~=0,2)),core,'UniformOutput',false);
        widths=cellfun(@(u)size(u,2),core);
        within=1-cellfun(@sum,occ)./max(1,widths.*cellfun(@nnz,occ));
        assert(all(within>=[.75 2/3 .75]-1e-12));
        file=fullfile(folder,sprintf('yeast_%s_%d.mat',block,j));
        save(file,'I','J','T','S','H','base','delta','rule','original','smoother','validation',...
            'before','quality','objective','occ','widths','within','-v7');
        fprintf('Yeast %s %d\n',block,j);
    end
end
end
