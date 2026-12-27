function run_penalty_v8_long(out)
%RUN_PENALTY_V8_LONG Fixed-ratio sensitivity to the number of sweeps.
% First run run_penalty_v8(out). The selected ratio in each fit stays
% frozen. Refit from the same initial predictor at 36 and 144 sweeps.
% Each fit recalibrates using validation only. CPU seconds include feature
% fitting and validation, excluding test prediction, I/O and grid search.
if nargin<1,out=fullfile('rerun','v8');end
root=fileparts(fileparts(mfilename('fullpath')));
folder=fullfile(out,'penalty_long');if ~exist(folder,'dir'),mkdir(folder);end
f=fopen(fullfile(out,'penalty_long.csv'),'w');assert(f>0);
closer=onCleanup(@()fclose(f)); %#ok<NASGU>
fprintf(f,['dataset,block,split,arm,ratio,cap,steps,objective,loss,validation,fit_cpu_seconds,' ...
    'acc,auc_example,macro,micro,auc_label,empty_A,empty_B,empty_C,zero_A,zero_B,zero_C,' ...
    'density_A,density_B,density_C\n']);
variants={[2 2],[2 1],[1 2],[1 1],'ridge'};
tags={'p22','p21','p12','p11','ridge'};
for key={'birds','emotions','genbase'}
    name=key{1};d=load(fullfile(root,'data',[name '.mat']),'X','Y');
    for b=7:8
        block=sprintf('v%d',b);
        for j=1:5
            [I,J,T]=v4_split(name,j,block,size(d.X,1));
            X=d.X(I,:);Y=d.Y(I,:);Q=d.X(J,:);V=d.Y(J,:);
            for a=1:numel(tags)
                tag=tags{a};file=sprintf('%s_%s_%d_%s.mat',name,block,j,tag);
                previous=fullfile(out,'penalty',file);
                start=load(previous,'h','ix');
                [~,best]=max([start.h.quality]);assert(best==start.ix);
                ratio=start.h(best).ratio;
                order=[36 144];if mod(a+j+b,2),order=fliplr(order);end
                for cap=order
                    t=cputime();
                    [p,h]=mlpc_penalty_v8(X,Y,Q,V,variants{a},16+j,ratio,cap);
                    seconds=cputime()-t;
                    prefix=start.h(best).objective;
                    assert(numel(h.objective)>=numel(prefix));
                    assert(max(abs(h.objective(1:numel(prefix))-prefix))<=1e-9*max(1,prefix(1)));
                    [S,H]=mlpc_infer(p,d.X(T,:));rule=p.rule;
                    if cap==36
                        prev=load(previous,'S','H');
                        assert(norm(S-prev.S,'fro')<1e-9&&isequal(H,prev.H));
                    else
                        save(fullfile(folder,file),'S','H','h','rule','I','J','T','-v7');
                    end
                    m=mlpc_metrics(d.Y(T,:),S,H);
                    fprintf(f,'%s,%s,%d,%s',name,block,j,tag);
                    fprintf(f,',%.15g',[ratio cap h.n_iter h.objective(end) h.loss h.quality seconds ...
                        m.acc m.auc m.macro m.micro m.auc_label reshape(h.stats',1,[])]);
                    fprintf(f,'\n');
                end
            end
            fprintf('Penalty sensitivity %s %s %d\n',name,block,j);
        end
    end
end
end
