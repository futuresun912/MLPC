function stress_cold_v7(path)
%STRESS_COLD_V7 Simulate novel labels on historical validation rows only.
% Remove training samples associated with any 1-to-3-positive label.
% Report every newly hidden label with a defined validation AUC.
if nargin<1,path=fullfile('rerun','v7','cold_stress.csv');end
folder=fileparts(path);if ~isempty(folder)&&~exist(folder,'dir'),mkdir(folder);end
fid=fopen(path,'w');assert(fid>=0);guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'block,split,label,removed_rows,initial_positives,validation_positives,v6,v7\n');
root=fileparts(fileparts(mfilename('fullpath')));
d=load(fullfile(root,'data','medical.mat'),'X','Y');scores=[];
for key={'main','extra','fresh','v4','v5','v6'}
    for j=1:5
        [I,J]=v4_split('medical',j,key{1},size(d.X,1));
        counts=sum(d.Y(I,:),1);
        group=counts>0 & counts<=3;
        drop=any(d.Y(I,group),2);
        X=d.X(I(~drop),:);Y=d.Y(I(~drop),:);Q=d.X(J,:);V=d.Y(J,:);
        [~,h]=mlpc_train_v7('medical',X,Y,Q,V,16+j);
        for k=reshape(find(group & any(V,1) & ~all(V,1)),1,[])
            assert(~any(Y(:,k)));
            pos=V(:,k)>0;
            a=auc(h.previousScores(:,k),pos);b=auc(h.scores(:,k),pos);
            fprintf(fid,'%s,%d,%d,%d,%d,%d,%.15g,%.15g\n',key{1},j,k,nnz(drop),counts(k),nnz(pos),a,b);
            scores(end+1,:)=[a,b]; %#ok<AGROW>
        end
    end
end
fprintf('Simulated cold labels (%d validation cases) %.6f -> %.6f\n',size(scores,1),mean(scores,1));
end

function value=auc(s,pos)
d=s(pos)-s(~pos)';value=mean((d(:)>0)+.5*(d(:)==0));
end
