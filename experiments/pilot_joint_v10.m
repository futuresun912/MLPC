function pilot_joint_v10(file)
%PILOT_JOINT_V10 Replay development on historical validation data only.
% At each dataset average equally across five metrics, three historical
% validation splits and three independently trained modes.
if nargin<1,file=fullfile('rerun','v10','joint_pilot.csv');end
root=fileparts(fileparts(mfilename('fullpath')));
folder=fileparts(file);if ~isempty(folder)&&~exist(folder,'dir'),mkdir(folder);end
fid=fopen(file,'w');assert(fid>=0);guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'dataset,split,recipe,arm,acc,auc,macro,micro,auc_label\n');
for key={'birds','emotions','genbase'}
    name=key{1};
    d=load(fullfile(root,'data',[name '.mat']),'X','Y');
    val=zeros(8,1);
    for j=1:3
        [I,J]=v4_split(name,j,'main',size(d.X,1));
        for a=1:8
            for mode={'joint','global','local'}
                [~,h]=mlpc_joint_v10(d.X(I,:),d.Y(I,:),d.X(J,:),d.Y(J,:),mode{1},16+j,a);
                m=h.validation;
                x=[m.acc m.auc m.macro m.micro m.auc_label];
                fprintf(fid,'%s,%d,%d,%s',name,j,a,mode{1});
                fprintf(fid,',%.5f',x);fprintf(fid,'\n');
                val(a)=val(a)+mean(x)/9;
            end
        end
    end
    [~,best]=max(val);
    fprintf('%s recommended recipe %d\n',name,best);
end
end
