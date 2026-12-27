function time_sparse(out)
%TIME_SPARSE Compare two estimators at an equal 10-sweep training budget.
% Fixed ranks L,10 and linear features, same split, seed, loss and lambdas.
% Sparsity constraints and update rules differ. Timings exclude file IO and
% include preprocessing, fitting, validation calibration and prediction.
% Rcv1s2 is excluded here due to dense V1 working memory.
root=fileparts(fileparts(mfilename('fullpath')));
if nargin<1,out=fullfile(root,'results','v2');end
if ~exist(out,'dir'),mkdir(out);end
f=fopen(fullfile(out,'timing.csv'),'w');assert(f>=0);
cleanup=onCleanup(@()fclose(f)); %#ok<NASGU>
fprintf(f,'dataset,trial,method,seconds,nnz,total,acc,auc,macro,micro\n');
for key={'birds','emotions','genbase','medical','yeast'}
    name=key{1};
    data=load(fullfile(root,'data',[name '.mat']),'X','Y');
    P=dlmread(fullfile(root,'protocol',[name '.csv']),',');n=size(data.X,1);
    a=round(.6*n);b=round(.8*n);
    X=data.X(P(:,1),:);Y=data.Y(P(:,1),:);
    opt=struct('max_iter',10,'tol',0,'lambda1',.01,'lambda2',.01,'seed',17,'warm_lambda',100);
    if issparse(X),opt.warm_lambda=.25;end
    for trial=0:4
        versions={'original','constrained'};
        if mod(trial,2),versions=fliplr(versions);end
        for kind=versions
            timer=tic;
            if strcmp(kind{1},'original')
                [p,h]=mlpc_train(X(1:a,:),Y(1:a,:),X(a+1:b,:),Y(a+1:b,:),opt);
                [S,H]=mlpc_infer(p,X(b+1:end,:));
            else
                [p,h]=mlpc_sparse_train(X(1:a,:),Y(1:a,:),X(a+1:b,:),Y(a+1:b,:),opt);
                [S,H]=mlpc_sparse_infer(p,X(b+1:end,:));
            end
            elapsed=toc(timer);assert(h.n_iter==opt.max_iter);
            if trial>0
                M=p.model;m=mlpc_metrics(Y(b+1:end,:),S,H);
                fprintf(f,'%s,%d,%s,%.12g,%d,%d,%.15g,%.15g,%.15g,%.15g\n',name,trial,kind{1},...
                    elapsed,nnz(M.A)+nnz(M.B)+nnz(M.C),numel(M.A)+numel(M.B)+numel(M.C),...
                    m.acc,m.auc,m.macro,m.micro);
                clear M
            end
            clear p h
        end
    end
    fprintf('%s paired timing complete.\n',name);
end
end
