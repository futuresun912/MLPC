function refit_medical_v4(out)
%REFIT_MEDICAL_V4 Diagnostic only. Keep V4 hyperparameters and thresholds.
% Refit on the 80% development pool before scoring the untouched 20%.
% Do not pool with run_v4, which always trains using only the first 60%.
if nargin<1,out=fullfile('rerun','v4');end
root=fileparts(fileparts(mfilename('fullpath')));
folder=fullfile(out,'predictions');if ~exist(folder,'dir'),mkdir(folder);end
d=load(fullfile(root,'data','medical.mat'),'X','Y');
f=fopen(fullfile(out,'medical_refit.csv'),'w');assert(f>=0);clean=onCleanup(@()fclose(f)); %#ok<NASGU>
fprintf(f,'block,split,acc,auc,macro,micro,auc_label,valid_unseen60,valid_unseen80,within_A,within_B,within_C\n');
for b={'main','extra','fresh','v4'}
    for j=1:5
        [I,J,T]=v4_split('medical',j,b{1},size(d.X,1));D=[I;J];
        p=mlpc_tail_v4(d.X(I,:),d.Y(I,:),d.X(J,:),d.Y(J,:),16+j);
        opts=p.options;rule=p.rule;
        q=mlpc_rank_fit(d.X(D,:),d.Y(D,:),opts);
        q=mlpc_tail_v4_terms(q,d.X(D,:),d.Y(D,:));q.rule=rule;
        [S,H]=mlpc_tail_v4_infer(q,d.X(T,:));
        v=mlpc_metrics(d.Y(T,:),S,H);
        valid=any(d.Y(T,:),1)&~all(d.Y(T,:),1);
        occ=cellfun(@(x)full(sum(x~=0,2)),{q.model.A,q.model.B,q.model.C},'UniformOutput',false);
        w=[size(q.model.A,2),size(q.model.B,2),size(q.model.C,2)];
        z=1-cellfun(@sum,occ)./max(1,w.*cellfun(@nnz,occ));
        assert(all(z>=[.75 2/3 .75]-1e-12));
        save(fullfile(folder,sprintf('refit_medical_%s_%d.mat',b{1},j)),'D','T','S','H','rule','occ','w','opts','-v7');
        fprintf(f,'%s,%d',b{1},j);
        fprintf(f,',%.16g',[v.acc,v.auc,v.macro,v.micro,v.auc_label,sum(valid&(p.count==0)),sum(valid&(q.count==0)),z]);
        fprintf(f,'\n');
    end
end
end
