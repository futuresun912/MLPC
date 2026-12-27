function run_multiview_v10(out,splits)
%RUN_MULTIVIEW_V10 Section VII diagnostic, two natural Yeast feature blocks.
% Fit the same objective and ranks from two training-only initializations.
if nargin<1,out=fullfile('rerun','v10');end
if nargin<2,splits=1:5;end
root=fileparts(fileparts(mfilename('fullpath')));
d=load(fullfile(root,'data','yeast.mat'),'X','Y');
folder=fullfile(out,'multiview');if ~exist(folder,'dir'),mkdir(folder);end
for j=splits
    [I,J,T]=v4_split('yeast',j,'v10',size(d.X,1));
    x=views(d.X(I,:));y=full(double(d.Y(I,:)));
    q=views(d.X(J,:));t=views(d.X(T,:));
    for setting={'random','ridge'}
        name=setting{1};t0=cputime;
        opt=struct('rank',[14,15,6],'lambda1',.01,'lambda2',.01,...
            'maxIter',16,'seed',16+j,'k',5,'tol',1e-4);
        if strcmp(name,'ridge')
            [opt.initial,r]=mvmlpc_ridge_start(x,y,6,.5);
            assert(isequal(r,opt.rank));
        end
        [m,h]=mvmlpc_fit(x,y,opt);
        validation=mvmlpc_predict(m,q);
        [rule,quality]=mlpc_calibrate(y,validation,d.Y(J,:));
        fitCPU=cputime-t0;t0=cputime;
        [S,parts]=mvmlpc_predict(m,t);
        H=mlpc_decide(S,rule);
        predictCPU=cputime-t0;
        assert(norm(S-parts.localScores-parts.globalScores,'fro')<1e-9);
        objective=h.objective;
        assert(all(isfinite(objective))&&all(diff(objective)<=1e-9));
        occ=cellfun(@(u)full(sum(u~=0,2)),m.cores,'UniformOutput',false);
        widths=cellfun(@(u)size(u,2),m.cores);
        within=1-cellfun(@sum,occ)./max(1,widths.*cellfun(@nnz,occ));
        total=m.parameterCount;dense=m.denseParameterCount;
        file=fullfile(folder,sprintf('%s_%d.mat',name,j));
        save(file,'I','J','T','S','H','rule','validation','quality','objective',...
            'fitCPU','predictCPU','occ','widths','within','total','dense','parts','-v7');
        fprintf('Multiview %s %d fit %.3f predict %.3f\n',name,j,fitCPU,predictCPU);
    end
end
end

function x=views(A)
x={full(double(A(:,1:79))),full(double(A(:,80:end)))};
for k=1:2
    x{k}=[bsxfun(@rdivide,x{k},max(1e-12,sqrt(sum(x{k}.^2,2)))),ones(size(A,1),1)];
end
end
