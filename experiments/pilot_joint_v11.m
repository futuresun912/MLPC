function pilot_joint_v11(file)
%PILOT_JOINT_V11 Replay the final gain/temperature development grid.
% This replay conditions on maps already explored on the same historical
% main data. Use as a provenance check only. Held-out rows are never read.
if nargin<1,file=fullfile('rerun','v11','joint_pilot.csv');end
folder=fileparts(file);if ~isempty(folder)&&~exist(folder,'dir'),mkdir(folder);end
root=fileparts(fileparts(mfilename('fullpath')));
fid=fopen(file,'w');assert(fid>=0);guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'dataset,split,beta,gain,acc,auc,macro,micro,auc_label\n');
for ds={'birds','emotions','genbase'}
    name=ds{1};d=load(fullfile(root,'data',[name '.mat']),'X','Y');
    gains=[.15 .35 .55];betas=[6 12 24 48];utility=zeros(numel(gains),numel(betas));
    for j=1:5
        [I,J]=v4_split(name,j,'main',size(d.X,1));
        X=d.X(I,:);Y=full(double(d.Y(I,:)));Q=d.X(J,:);V=full(double(d.Y(J,:)));
        [p,h]=mlpc_joint_v11(X,Y,Q,V,16+j);
        U=mlpc_joint_v11_map(Q,p);
        D=full(U*p.anchor.centers');
        D=bsxfun(@minus,D,max(D,[],2));
        for b=1:numel(betas)
            W=exp(betas(b)*D);
            L=bsxfun(@rdivide,W,sum(W,2))*p.anchor.codes;
            for g=1:numel(gains)
                z=(1-gains(g))*h.parts.common+gains(g)*L;
                S=mlpc_joint_v10_offset(p,Q,z);
                [~,~,m]=mlpc_calibrate(Y,S,V);
                val=[m.acc,m.auc,m.macro,m.micro,m.auc_label];
                fprintf(fid,'%s,%d,%d,%.2f',name,j,betas(b),gains(g));
                fprintf(fid,',%.12g',val);fprintf(fid,'\n');
                utility(g,b)=utility(g,b)+mean(val)/5;
            end
        end
    end
    [best,idx]=max(utility(:));[g,b]=ind2sub(size(utility),idx);
    fprintf('%s validation gain %.2f beta %d mean %.6f\n',name,gains(g),betas(b),best);
end
end
