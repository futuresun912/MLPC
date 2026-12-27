function time_v6(path,reps)
%TIME_V6 Compare two immutable inference snapshots of the same fitted TT.
% Timings are medians of alternating, warmed calls, including preprocessing.
if nargin<1,path=fullfile('rerun','v6','cache_speed.csv');end
if nargin<2,reps=7;end
folder=fileparts(path);if ~isempty(folder)&&~exist(folder,'dir'),mkdir(folder);end
fid=fopen(path,'w');assert(fid>=0);guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'dataset,block,split,rows,reps,baseline_build_s,packed_build_s,baseline_cpu_s,packed_cpu_s,speedup,max_error,changed_decisions\n');
root=fileparts(fileparts(mfilename('fullpath')));
% Both arms predict with the same fitted V6 estimator and frozen geometry.
block='v6';
for dataset={'medical','genbase'}
    name=dataset{1};
    data=load(fullfile(root,'data',[name '.mat']),'X');
    for j=1:2
        [~,~,T]=v4_split(name,j,block,size(data.X,1));
        p=fit_v6(name,j,block);
        t=cputime;base=mlpc_snapshot(p,false);f=@(q)predict_v6(base,q);baseline=cputime-t;
        t=cputime;g=compile_v6(p);packed=cputime-t;
        for n=[1 8 32 numel(T)]
            q=data.X(T(1:n),:);
            [a,b,c]=f(q);[u,v,w]=g(q);
            err=max(abs(a(:)-u(:)));changed=nnz(b~=v);
            assert(err<1e-10&&changed==0&&isequal(c.indices,w.indices));
            assert(max(abs(c.similarity(:)-w.similarity(:)))<1e-12);
            x=zeros(reps,1);y=x;
            for i=1:reps
                if mod(i,2)
                    x(i)=measure(f,q);y(i)=measure(g,q);
                else
                    y(i)=measure(g,q);x(i)=measure(f,q);
                end
            end
            row=sprintf('%s,%s,%d,%d,%d,%.7g,%.7g,%.7g,%.7g,%.6g,%.4g,%d',...
                name,block,j,n,reps,baseline,packed,median(x),median(y),median(x)/median(y),err,changed);
            fprintf(fid,'%s\n',row);disp(row);
        end
        clear f g p base
    end
end
end

function t=measure(f,q)
t=cputime;[~,~,~]=f(q);t=cputime-t;
end
