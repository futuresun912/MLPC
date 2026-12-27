function run_baseline_v8(out)
%RUN_BASELINE_V8 Refit the V7 joint-only control on V8 holdouts.
% No permutations needed. Match the V7 first linear recipe and the
% V8 graph study except for setting the mixing parameter to zero.
if nargin<1,out=fullfile('rerun','v8');end
if ~exist(out,'dir'),mkdir(out);end
root=fileparts(fileparts(mfilename('fullpath')));
file=fullfile(out,'baseline.csv');f=fopen([file '.tmp'],'w');assert(f>=0);
closer=onCleanup(@()fclose(f));
fprintf(f,'dataset,block,split,transfer,base,alpha,validation,acc,auc,macro,micro,auc_label\n');
for key={'rcv1s2','birds','emotions','genbase','medical','yeast'}
    name=key{1};d=load(fullfile(root,'data',[name '.mat']),'X','Y');
    plan=mlpc_shortlist(name);a=plan(1,:);
    for j=1:5
        [I,J,T]=v4_split(name,j,'v8',size(d.X,1));
        opt=struct('mode','joint','transfer',0,'r2',10,'seed',16+j,'warm_lambda',a(2),...
            'lambda1',a(3),'lambda2',a(4),'max_iter',a(5),'local_scale',a(6));
        p=mlpc_personal_v8(d.X(I,:),d.Y(I,:),d.X(J,:),d.Y(J,:),opt);
        [S,H]=mlpc_infer(p,d.X(T,:));m=mlpc_metrics(d.Y(T,:),S,H);
        fprintf(f,'%s,v8,%d,0,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n',...
            name,j,p.rule.base,p.rule.alpha,p.validation_score,m.acc,m.auc,m.macro,m.micro,m.auc_label);
        fprintf('V7 linear joint replay %s v8 %d.\n',name,j);
        clear p
    end
end
clear closer
movefile([file '.tmp'],file,'f');
end
