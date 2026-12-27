function time_personal_v9(file,names)
%TIME_PERSONAL_V9 Paired end-to-end CPU times, fixed 64-step Weber solver.
% Run setup_mlpc and build_weber_v7 first. No test labels are required.
if nargin<1,file=fullfile('rerun','v9','weber_speed.csv');end
if nargin<2,names={'birds','emotions','genbase','medical','yeast','rcv1s2'};end
root=fileparts(fileparts(mfilename('fullpath')));
assert(exist('mlpc_weber_v7_mex','file')==3);
folder=fileparts(file);if ~isempty(folder)&&~exist(folder,'dir'),mkdir(folder);end
fid=fopen(file,'w');assert(fid>=0);cleanup=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'dataset,split,rows,round,repeats,fast_first,portable_cpu,fast_cpu,speedup,max_error,changed\n');
for key=names
    name=key{1};
    d=load(fullfile(root,'data',[name '.mat']),'X','Y');
    [I,J,T]=v4_split(name,1,'v9',size(d.X,1));
    a=mlpc_shortlist(name);
    opt=struct('warm_lambda',a(1,2),'lambda1',a(1,3),'lambda2',a(1,4),...
        'max_iter',a(1,5),'local_scale',a(1,6),'seed',17);
    p=mlpc_personal_v9(d.X(I,:),d.Y(I,:),d.X(J,:),d.Y(J,:),opt);
    f=p;f.model.fastWeber=true;X=d.X(T,:);
    [A,B]=mlpc_infer(p,X);[C,D]=mlpc_infer(f,X);
    err=max(abs(A(:)-C(:)));change=nnz(B~=D);
    assert(err<1e-9&&change==0);
    count=max(1,ceil(420/numel(T)));
    for j=1:4
        if mod(j,2)==1
            b=timer_loop(f,X,count);a=timer_loop(p,X,count);
        else
            a=timer_loop(p,X,count);b=timer_loop(f,X,count);
        end
        fprintf(fid,'%s,1,%d,%d,%d,%d,%.10g,%.10g,%.10g,%.10g,%d\n',...
            name,numel(T),j,count,mod(j,2),a,b,a/b,err,change);
    end
    fprintf('%s max error %g\n',name,err);
    clear p f d
end
end

function s=timer_loop(p,X,n)
t=cputime;
for i=1:n,[S,H]=mlpc_infer(p,X);end
s=(cputime-t)/n;
end
