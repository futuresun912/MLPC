function run_linear_v9(out,names,blocks,splits)
%RUN_LINEAR_V9 Fit one linear joint ESTF per split and save audit records.
%   run_linear_v9(); then python tools/audit_linear_v9.py --directory rerun/v9
if nargin<1,out=fullfile('rerun','v9');end
if nargin<2,names={'birds','emotions','genbase','medical','yeast','rcv1s2'};end
if nargin<3,blocks={'v9','v8'};end
if nargin<4,splits=1:5;end
if ischar(names),names={names};end
if ischar(blocks),blocks={blocks};end
folder=fullfile(out,'linear');if ~exist(folder,'dir'),mkdir(folder);end
root=fileparts(fileparts(mfilename('fullpath')));
for k=reshape(names,1,[])
    name=k{1};
    assert(ismember(name,{'birds','emotions','genbase','medical','yeast','rcv1s2'}));
    d=load(fullfile(root,'data',[name '.mat']),'X','Y');
    for b=reshape(blocks,1,[])
        block=b{1};
        for j=reshape(splits,1,[])
            [I,J,T]=v4_split(name,j,block,size(d.X,1));
            t=cputime;
            [p,h,search]=mlpc_linear_v9(d.X(I,:),d.Y(I,:),d.X(J,:),d.Y(J,:),16+j);
            fitTime=cputime-t;
            t=cputime;
            [S,H,parts]=mlpc_infer(p,d.X(T,:));
            predictTime=cputime-t;
            scores=mlpc_metrics(d.Y(T,:),S,H);
            rule=p.rule;quality=p.validation_score;index=p.index;
            objective=h.objective;opt=p.model.opt;keep=p.features.keep;
            local=parts.local;common=parts.globalScores;
            cores={p.model.A,p.model.B,p.model.C};
            occ=cellfun(@(a)full(sum(a~=0,2)),cores,'UniformOutput',false);
            widths=cellfun(@(a)size(a,2),cores);
            within=search(index,4:6);
            tag=sprintf('%s_%s_%d',name,block,j);
            save(fullfile(folder,[tag '.mat']),'I','J','T','S','H','scores','rule',...
                'quality','search','index','objective','opt','keep','local','common',...
                'occ','widths','within','fitTime','predictTime','-v7');
            fprintf('%s  %.2f CPU seconds  zero %.3f %.3f %.3f\n',tag,fitTime+predictTime,within);
        end
    end
end
end
