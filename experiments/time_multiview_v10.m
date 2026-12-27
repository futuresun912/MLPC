function time_multiview_v10(file)
%TIME_MULTIVIEW_V10 Matched CPU comparisons on real two-view Yeast data.
if nargin<1,file=fullfile('rerun','v10','multiview_speed.csv');end
root=fileparts(fileparts(mfilename('fullpath')));
d=load(fullfile(root,'data','yeast.mat'),'X','Y');
[I,~,T]=v4_split('yeast',1,'v10',size(d.X,1));
X=views(d.X(I,:));Y=full(double(d.Y(I,:)));Q=views(d.X(T,:));
[F,r]=mvmlpc_ridge_start(X,Y,6,.5);
opt=struct('rank',r,'lambda1',.01,'lambda2',.01,'maxIter',16,...
    'seed',17,'k',5,'tol',1e-4,'initial',{F});
folder=fileparts(file);if ~isempty(folder)&&~exist(folder,'dir'),mkdir(folder);end
fid=fopen(file,'w');assert(fid>=0);cleanup=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'round,fast_first,train_old,train_new,train_ratio,predict_old,predict_new,predict_ratio,score_error,objective_error,steps\n');
for rep=0:4
    for fast=logical(mod(rep+(0:1),2))
        index=1+fast;opt.cache=fast;
        timer=cputime;[m,h]=mvmlpc_fit(X,Y,opt);fit(index)=cputime-timer; %#ok<AGROW>
        timer=cputime;Z=mvmlpc_predict(m,Q);pred(index)=cputime-timer; %#ok<AGROW>
        if fast==mod(rep,2)
            S=Z;G=m.cores;history=h;
        else
            err=max(abs(S(:)-Z(:)));change=max(abs(history.objective-h.objective));
            assert(err<1e-8 && isequal(G,m.cores) && isequal(h,history));
        end
    end
    if rep>0
        fprintf(fid,'%d,%d,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%d\n',...
            rep,mod(rep,2),fit,fit(1)/fit(2),pred,pred(1)/pred(2),err,change,h.iterations);
    end
    fprintf('Run %d train %.3f predict %.3f error %.3g\n',rep,fit(1)/fit(2),pred(1)/pred(2),err);
end
end

function x=views(A)
x={full(double(A(:,1:79))),full(double(A(:,80:end)))};
for k=1:2
    x{k}=[bsxfun(@rdivide,x{k},max(1e-12,sqrt(sum(x{k}.^2,2)))),ones(size(A,1),1)];
end
end
