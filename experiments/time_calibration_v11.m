function time_calibration_v11(file)
%TIME_CALIBRATION_V11 Compare the complete 66-rule search on validation only.
% Each arm returns the same rule, value and metrics, including undefined AUC.
if nargin<1,file=fullfile('rerun','v11','calibration_speed.csv');end
assert(exist('mlpc_counts_v11_mex','file')==3);
root=fileparts(fileparts(mfilename('fullpath')));
folder=fileparts(file);if ~isempty(folder)&&~exist(folder,'dir'),mkdir(folder);end
fid=fopen(file,'w');assert(fid>=0);guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'dataset,rows,labels,round,fast_first,repeats,old_cpu,new_cpu,ratio,base,alpha,changed\n');
for ds={'birds','emotions','genbase','medical','yeast','rcv1s2'}
    name=ds{1};d=load(fullfile(root,'data',[name '.mat']),'X','Y');
    [I,J]=v4_split(name,1,'v11',size(d.X,1));
    Y=d.Y(I,:);Q=d.X(J,:);V=d.Y(J,:);
    p=mlpc_pipeline(d.X(I,:),Y,Q,V,'extended',name,17);
    S=predict_v7(p,Q);
    [r,v,m]=mlpc_calibrate(Y,S,V,false);
    [q,w,h]=mlpc_calibrate(Y,S,V,true);
    assert(isequaln(r,q)&&isequaln(v,w)&&isequaln(m,h));
    count=1+4*(numel(S)<20000);
    for j=1:6
        for fast=logical(mod(j+(0:1),2))
            t=cputime;
            for it=1:count
                [a,b,c]=mlpc_calibrate(Y,S,V,fast); %#ok<ASGLU>
            end
            elapsed(1+fast)=(cputime-t)/count; %#ok<AGROW>
        end
        fprintf(fid,'%s,%d,%d,%d,%d,%d,%.12g,%.12g,%.12g,%g,%g,0\n',name,...
            size(S,1),size(S,2),j,mod(j,2),count,elapsed,elapsed(1)/elapsed(2),r.base,r.alpha);
    end
    fprintf('%s rules match\n',name);
    clear p d
end
end
