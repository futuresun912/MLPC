function time_v7(path,reps)
%TIME_V7 Median single-thread CPU of the same compiled model, optional MEX.
% Seven alternating calls after warmup, including map, score and decisions.
% Measure only the native implementation's intended small-batch regime.
if nargin<1,path=fullfile('rerun','v7','speed.csv');end
if nargin<2,reps=7;end
assert(exist('mlpc_weber_v7_mex','file')==3,'Build the optional module first.');
folder=fileparts(path);if ~isempty(folder)&&~exist(folder,'dir'),mkdir(folder);end
fid=fopen(path,'w');assert(fid>=0);guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'dataset,block,split,rows,reps,matlab_cpu_s,native_cpu_s,speedup,max_score_error,max_code_error,changed_decisions\n');
root=fileparts(fileparts(mfilename('fullpath')));
for key={'medical','genbase','birds','emotions','yeast','rcv1s2'}
    name=key{1};data=load(fullfile(root,'data',[name '.mat']),'X');
    for j=1:2
        [~,~,T]=v4_split(name,j,'v7',size(data.X,1));
        p=fit_v7(name,j,'v7');
        assert(any(any(p.model.B(1:end-1,:))) && size(p.model.B,2)<=128);
        f=compile_v7(p,false,false);g=compile_v7(p,false,true);
        for n=[1 8 32 min(128,numel(T))]
            q=data.X(T(1:n),:);
            [a,b,c]=f(q);[u,v,w]=g(q);
            err=max(abs(a(:)-u(:)));changed=nnz(b~=v);
            coef=max(abs(c.Bquery(:)-w.Bquery(:)));
            assert(err<1e-9&&coef<1e-9&&changed==0&&isequal(c.indices,w.indices));
            x=zeros(reps,1);y=x;
            for r=1:reps
                if mod(r,2)
                    x(r)=measure(f,q);y(r)=measure(g,q);
                else
                    y(r)=measure(g,q);x(r)=measure(f,q);
                end
            end
            row=sprintf('%s,v7,%d,%d,%d,%.8g,%.8g,%.7g,%.5g,%.5g,%d',...
                name,j,n,reps,median(x),median(y),median(x)/median(y),err,coef,changed);
            fprintf(fid,'%s\n',row);disp(row);
        end
        clear f g p
    end
end
end

function t=measure(f,q)
t=cputime;[~,~,~]=f(q);t=cputime-t;
end
