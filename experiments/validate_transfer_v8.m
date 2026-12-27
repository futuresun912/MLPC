function [weight,means]=validate_transfer_v8(file)
%VALIDATE_TRANSFER_V8 Reproduce the small historical validation pilot.
% The first three original training and validation partitions of the five
% smaller datasets determine one common transfer weight. No test rows.
% Joint, local and global share their seeds and hyperparameters. Only
% the joint validation average determines the extension's weight.
if nargin<1,file=fullfile('rerun','v8','transfer_validation.csv');end
folder=fileparts(file);if ~isempty(folder)&&~exist(folder,'dir'),mkdir(folder);end
root=fileparts(fileparts(mfilename('fullpath')));
fid=fopen(file,'w');assert(fid>=0);
closer=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'dataset,split,mode,transfer,quality,acc,auc,macro,micro,auc_label\n');
grid=[0 .35 .65 .85];means=zeros(size(grid));count=0;
for name={'birds','emotions','genbase','medical','yeast'}
    d=load(fullfile(root,'data',[name{1} '.mat']),'X','Y');
    plan=mlpc_shortlist(name{1});a=plan(1,:);
    cfg=struct('bias',1,'text',issparse(d.X),'transform',1);
    if cfg.text,cfg.bias=.1;end
    for j=1:3
        [I,J]=v4_split(name{1},j,'main',size(d.Y,1));
        [Z,N,f]=mlpc_features(d.X(I,:),cfg);[Q,Qn]=mlpc_features(d.X(J,:),f);
        opt=struct('r2',10,'warm_lambda',a(2),'lambda1',a(3),'lambda2',a(4),...
            'max_iter',a(5),'local_scale',a(6),'seed',16+j);
        for k=1:numel(grid)
            for mode={'joint','local','global'}
                opt.transfer=grid(k);opt.mode=mode{1};
                if k>1&&strcmp(opt.mode,'global'),continue;end
                m=mlpc_sparse_fit(Z,d.Y(I,:),N,opt);
                S=mlpc_predict(m,Q,Qn,5);
                [~,v,z]=mlpc_calibrate(d.Y(I,:),S,d.Y(J,:));
                fprintf(fid,'%s,%d,%s,%.2f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n',...
                    name{1},j,opt.mode,grid(k),v,z.acc,z.auc,z.macro,z.micro,z.auc_label);
                if strcmp(opt.mode,'joint'),means(k)=means(k)+v;end
            end
        end
        count=count+1;
    end
end
means=means/count;[~,idx]=max(means);weight=grid(idx);
end
