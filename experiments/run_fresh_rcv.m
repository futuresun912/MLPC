function run_fresh_rcv(out)
%RUN_FRESH_RCV Keep the unchanged, single Rcv1s2 recipe on V3 partitions.
% Spare disk by storing the unique score matrix and validation data once.
if nargin<1,out=fullfile(fileparts(fileparts(mfilename('fullpath'))),'results','v3');end
root=fileparts(fileparts(mfilename('fullpath')));
P=dlmread(fullfile(root,'protocol','fresh','rcv1s2.csv'),',');
data=load(fullfile(root,'data','rcv1s2.mat'),'X','Y');
n=size(data.X,1);a=round(.6*n);b=round(.8*n);
assert(isequal(sort(P,1),repmat((1:n)',1,5)));
folder=fullfile(out,'predictions','rcv');if ~exist(folder,'dir'),mkdir(folder);end
path=fullfile(out,'rcv_fresh.csv');
f=fopen([path '.tmp'],'w');assert(f>=0);cleanup=onCleanup(@()fclose(f));
fprintf(f,'dataset,split,acc,auc,macro,micro,auc_label,within_A,within_B,within_C,iterations\n');
v=mlpc_shortlist('rcv1s2');
for j=1:5
    I=P(1:a,j);J=P(a+1:b,j);T=P(b+1:end,j);
    opt=struct('map',v(1),'warm_lambda',v(2),'lambda1',v(3),'lambda2',v(4),...
        'max_iter',v(5),'local_scale',v(6),'cold',logical(v(7)),'seed',16+j,'gamma',v(9));
    [p,h,~,val]=mlpc_sparse_train(data.X(I,:),data.Y(I,:),data.X(J,:),data.Y(J,:),opt);
    [S,H]=mlpc_sparse_infer(p,data.X(T,:));m=mlpc_metrics(data.Y(T,:),S,H);
    rule=p.rule;core={p.model.A,p.model.B,p.model.C};
    occ=cellfun(@(u)full(sum(u~=0,2)),core,'UniformOutput',false);
    widths=cellfun(@(u)size(u,2),core);
    within=1-cellfun(@sum,occ)./max(1,widths.*cellfun(@nnz,occ));
    assert(all(within>=[.75 2/3 .75]-1e-12));
    save(fullfile(folder,sprintf('fresh_%d.mat',j)),'S','H','h','I','J','T','val','rule','occ','widths','-v7');
    fprintf(f,'rcv1s2,%d',j);
    fprintf(f,',%.16g',[m.acc m.auc m.macro m.micro m.auc_label within h.n_iter]);fprintf(f,'\n');
    fprintf('Rcv1s2 %d done.\n',j);
    clear core p h val S H
end
clear cleanup
movefile([path '.tmp'],path,'f');
end
