function time_sparse_v11(file)
%TIME_SPARSE_V11 Matched warm models. Only the sparse kernel differs.
% Build the optional kernels with build_native_v11 first.
if nargin<1,file=fullfile('rerun','v11','sparse_speed.csv');end
assert(exist('mlpc_weber_v7_mex','file')==3&&exist('mlpc_sparse_v11_mex','file')==3);
root=fileparts(fileparts(mfilename('fullpath')));
folder=fileparts(file);if ~isempty(folder)&&~exist(folder,'dir'),mkdir(folder);end
fid=fopen(file,'w');assert(fid>=0);guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'dataset,rows,train_rows,round,fast_first,repeats,old_cpu,new_cpu,ratio,error,changed,neighbor_changes\n');
for ds={'genbase','medical','rcv1s2'}
    name=ds{1};
    d=load(fullfile(root,'data',[name '.mat']),'X','Y');
    [I,J,T]=v4_split(name,1,'v11',size(d.X,1));
    p=mlpc_train_v7(name,d.X(I,:),d.Y(I,:),d.X(J,:),d.Y(J,:),17);
    old=compile_v7(p,true,true);new=compile_v11(p,true);
    for rows=[1 32 numel(T)]
        X=d.X(T(1:rows),:);
        [A,H,a]=old(X);[B,D,b]=new(X);
        err=max(abs(A(:)-B(:)));changed=nnz(H~=D);diffIds=nnz(a.indices~=b.indices);
        assert(err<1e-9&&changed==0&&diffIds==0);
        n=1+3*(rows<100)+3*(rows==1);
        for j=1:6
            if mod(j,2)==1
                y=measure(new,X,n);x=measure(old,X,n);
            else
                x=measure(old,X,n);y=measure(new,X,n);
            end
            fprintf(fid,'%s,%d,%d,%d,%d,%d,%.12g,%.12g,%.12g,%.12g,%d,%d\n',...
                name,rows,numel(I),j,mod(j,2),n,x,y,x/y,err,changed,diffIds);
        end
        fprintf('%s %d discrepancy %.4g\n',name,rows,err);
    end
    clear p old new
end
end

function s=measure(f,X,n)
t=cputime;
for j=1:n
    [S,H]=f(X); %#ok<ASGLU>
end
s=(cputime-t)/n;
end
