function time_packed_v9(file)
%TIME_PACKED_V9 Complement the tiled-only comparison on wide sparse input.
% Build the native loop first. Exclude compilation from per-batch times.
if nargin<1,file=fullfile('rerun','v9','packed_speed.csv');end
assert(exist('mlpc_weber_v7_mex','file')==3);
root=fileparts(fileparts(mfilename('fullpath')));
d=load(fullfile(root,'data','rcv1s2.mat'),'X','Y');
[I,J,T]=v4_split('rcv1s2',1,'v9',size(d.X,1));
a=mlpc_shortlist('rcv1s2');
opt=struct('warm_lambda',a(1,2),'lambda1',a(1,3),'lambda2',a(1,4),...
    'max_iter',a(1,5),'local_scale',a(1,6),'seed',17);
p=mlpc_personal_v9(d.X(I,:),d.Y(I,:),d.X(J,:),d.Y(J,:),opt);
t=cputime;fast=compile_personal_v9(p,true);build=cputime-t;
base=@(X)mlpc_infer(p,X);
folder=fileparts(file);if ~isempty(folder)&&~exist(folder,'dir'),mkdir(folder);end
fid=fopen(file,'w');assert(fid>=0);cleanup=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'dataset,split,rows,round,repeats,fast_first,portable_cpu,fast_cpu,speedup,max_error,changed,pack_cpu\n');
for n=[1,32,numel(T)]
    X=d.X(T(1:n),:);[A,B]=base(X);[C,D]=fast(X);
    err=max(abs(A(:)-C(:)));change=nnz(B~=D);
    assert(err<1e-9&&change==0);
    count=1+(n<100);
    for j=1:4
        if mod(j,2)==1
            b=timer_loop(fast,X,count);a=timer_loop(base,X,count);
        else
            a=timer_loop(base,X,count);b=timer_loop(fast,X,count);
        end
        fprintf(fid,'rcv1s2,1,%d,%d,%d,%d,%.10g,%.10g,%.10g,%.10g,%d,%.10g\n',...
            n,j,count,mod(j,2),a,b,a/b,err,change,build);
        fprintf('rows %d speed %g error %g\n',n,a/b,err);
    end
end
end

function s=timer_loop(f,X,n)
t=cputime;
for i=1:n,[S,H]=f(X);end %#ok<ASGLU>
s=(cputime-t)/n;
end
