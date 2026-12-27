function run_penalty_v8(out,names,blocks,splits)
%RUN_PENALTY_V8 Joint linear ESTF. No hard supports or scoring extensions.
%   run_penalty_v8() writes candidate diagnostics and selected test scores.
%   Each output folder is a standalone experiment. A subset run replaces
%   that folder's summary tables. Use a new folder for each subset.
if nargin<1,out=fullfile('rerun','v8');end
if nargin<2,names={'birds','emotions','genbase'};end
if nargin<3,blocks={'v7','v8'};end
if nargin<4,splits=1:5;end
if ischar(names),names={names};end
if ischar(blocks),blocks={blocks};end
folder=fullfile(out,'penalty');if ~exist(folder,'dir'),mkdir(folder);end
root=fileparts(fileparts(mfilename('fullpath')));
c=fopen(fullfile(out,'penalty_candidates.csv'),'w');
f=fopen(fullfile(out,'penalty_fits.csv'),'w');
g=fopen(fullfile(out,'penalty_summary.csv'),'w');
assert(min([c f g])>0);
closer=onCleanup(@()close_all(c,f,g)); %#ok<NASGU>
stats=['empty_A,empty_B,empty_C,zero_A,zero_B,zero_C,density_A,density_B,density_C'];
fields=['acc,auc_example,macro,micro,auc_label,' stats];
fprintf(c,['dataset,block,split,arm,index,ratio,lambda,validation,steps,initial_loss,initial_objective,'...
    'loss,objective,selected,' stats '\n']);
fprintf(f,['dataset,block,split,arm,index,ratio,lambda,validation,' fields '\n']);
fprintf(g,['dataset,block,arm,n,' fields '\n']);
variants={[2 2],[2 1],[1 2],[1 1],'ridge'};
tags={'p22','p21','p12','p11','ridge'};
for k=reshape(names,1,[])
    name=k{1};
    assert(ismember(name,{'birds','emotions','genbase'}));
    d=load(fullfile(root,'data',[name '.mat']),'X','Y');
    results=zeros(numel(blocks)*numel(splits),14,numel(variants));
    bidx=zeros(size(results,1),1);id=0;
    for b=1:numel(blocks)
        block=blocks{b};
        for j=reshape(splits,1,[])
            [I,J,T]=v4_split(name,j,block,size(d.X,1));
            id=id+1;bidx(id)=b;
            for a=1:numel(variants)
                tag=tags{a};
                [p,h]=mlpc_penalty_v8(d.X(I,:),d.Y(I,:),d.X(J,:),d.Y(J,:),variants{a},16+j);
                ix=p.index;
                if a==1
                    init=[h.initial_loss];obj=arrayfun(@(u)u.objective(1),h);
                else
                    assert(max(abs(init-[h.initial_loss]))<1e-8*max(1,max(init)));
                    assert(max(abs(obj-arrayfun(@(u)u.objective(1),h)))<1e-8*max(1,max(obj)));
                end
                for z=1:numel(h)
                    t=h(z);
                    fprintf(c,'%s,%s,%d,%s,%d',name,block,j,tag,z);
                    write_row(c,[t.ratio t.lambda t.quality t.n_iter t.initial_loss ...
                        t.objective(1) t.loss t.objective(end) z==ix reshape(t.stats',1,[])]);
                end
                [S,H]=mlpc_infer(p,d.X(T,:));
                score=mlpc_metrics(d.Y(T,:),S,H);
                numbers=[score.acc score.auc score.macro score.micro score.auc_label reshape(h(ix).stats',1,[])];
                results(id,:,a)=numbers;
                fprintf(f,'%s,%s,%d,%s,%d',name,block,j,tag,ix);
                write_row(f,[h(ix).ratio h(ix).lambda h(ix).quality numbers]);
                rule=p.rule;
                file=sprintf('%s_%s_%d_%s.mat',name,block,j,tag);
                save(fullfile(folder,file),'I','J','T','S','H','rule','h','ix','tag','-v7');
            end
            fprintf('Penalty audit %s %s %d\n',name,block,j);
        end
    end
    for b=0:numel(blocks)
        if b==0,block='all';rows=bidx>0;else,block=blocks{b};rows=bidx==b;end
        for a=1:numel(tags)
            fprintf(g,'%s,%s,%s,%d',name,block,tags{a},sum(rows));
            write_row(g,mean(results(rows,:,a),1));
        end
    end
end
end

function write_row(fid,r)
fprintf(fid,',%.15g',r);fprintf(fid,'\n');
end

function close_all(c,f,g)
fclose(c);fclose(f);fclose(g);
end
