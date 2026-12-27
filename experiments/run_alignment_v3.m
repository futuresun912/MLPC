function run_alignment_v3(out)
%RUN_ALIGNMENT_V3 Secondary metadata diagnostic. No test-time remapping.
root=fileparts(fileparts(mfilename('fullpath')));
if nargin<1,out=fullfile(root,'results','v3');end
store=fullfile(out,'predictions','alignment');if ~exist(store,'dir'),mkdir(store);end
d=load(fullfile(root,'data','medical.mat'),'X','Y');
f=fopen(fullfile(out,'alignment.csv'),'w');assert(f>=0);
cleanup=onCleanup(@()fclose(f)); %#ok<NASGU>
fprintf(f,'block,split,val_label_auc,base,alpha,acc,auc,macro,micro,auc_label,max_row_error\n');
for block={'main','extra','fresh'}
    for j=1:5
        name=sprintf('rank_medical_joint_%s_%d',block{1},j);
        tag=fullfile(out,'predictions','rank',name);
        z=load([tag '_validation.mat'],'I','V','T','selection');
        I=z.I;V=z.V;T=z.T;
        [p,R]=mlpc_align_prior(d.X(I,:),d.Y(I,:));
        Sv=mlpc_terms_infer(p,d.X(V,:),z.selection.validation(:,:,z.selection.choice));
        [p.rule,~,v]=mlpc_calibrate(d.Y(I,:),Sv,d.Y(V,:));
        q=load([tag '_60.mat'],'S');
        [S,H]=mlpc_terms_infer(p,d.X(T,:),q.S);
        m=mlpc_metrics(d.Y(T,:),S,H);
        fprintf(f,'%s,%d',block{1},j);
        fprintf(f,',%.16g',[v.auc_label p.rule.base p.rule.alpha m.acc m.auc m.macro m.micro ...
            m.auc_label max(abs(sum(R,2)-1))]);fprintf(f,'\n');
        save(fullfile(store,[name '.mat']),'I','V','T','p','R','S','H','Sv','-v7');
    end
end
end
