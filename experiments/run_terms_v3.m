function run_terms_v3(out)
%RUN_TERMS_V3 Independent Medical text diagnostic outside the primary table.
% Run after run_rank_v3 for all three blocks of joint Medical. No 80% fit.
% The fixed 0.1 token and 0.03 confidence coefficients were piloted on
% main validation scores. The same recipe applies unchanged to extra and
% fresh. Repeated partitions can overlap. The confidence-only comparison
% excludes all lexical evidence. Only threshold calibration uses validation.
root=fileparts(fileparts(mfilename('fullpath')));
if nargin<1,out=fullfile(root,'results','v3');end
store=fullfile(out,'predictions','terms');
if ~exist(store,'dir'),mkdir(store);end
d=load(fullfile(root,'data','medical.mat'),'X','Y');
f=fopen(fullfile(out,'terms.csv'),'w');assert(f>=0);
cleanup=onCleanup(@()fclose(f)); %#ok<NASGU>
g=fopen(fullfile(out,'terms_coverage.csv'),'w');assert(g>=0);
cleanupCoverage=onCleanup(@()fclose(g)); %#ok<NASGU>
fprintf(g,['block,split,train_labels,labels_with_token_match,labels_without_match,' ...
    'unseen_labels,unique_prior_tokens,prior_tokens_seen,positive_pairs,matched_positive_pairs\n']);
fprintf(f,['block,split,arm,gain,discount,base,alpha,validation_label_auc,' ...
    'acc,auc,macro,micro,auc_label,valid_labels\n']);
for block={'main','extra','fresh'}
    protocol=fullfile(root,'protocol');
    if ~strcmp(block{1},'main'),protocol=fullfile(protocol,block{1});end
    P=dlmread(fullfile(protocol,'medical.csv'),',');
    n=size(P,1);a=round(.6*n);b=round(.8*n);
    for j=1:5
        name=sprintf('rank_medical_joint_%s_%d',block{1},j);
        tag=fullfile(out,'predictions','rank',name);
        z=load([tag '_validation.mat'],'I','V','T','selection','rule');
        I=z.I;V=z.V;T=z.T;
        assert(isequal([I;V;T],P(:,j))&&numel(I)==a&&numel(V)==b-a);
        raw=z.selection.validation(:,:,z.selection.choice);
        base=mlpc_terms_fit(d.X(I,:),d.Y(I,:));
        % Training-only coverage diagnostic. No column remapping or
        % data-specific additions to the external prior are made.
        B=sparse(d.X(I,:)~=0);Y=d.Y(I,:);prior=mlpc_term_prior();
        matched=(B*prior>0)&Y;tokens=any(prior,2);seen=any(B,1)';
        known=nnz(any(Y,1));covered=nnz(any(matched,1));
        fprintf(g,'%s,%d',block{1},j);
        fprintf(g,',%d',[known covered known-covered size(Y,2)-known nnz(tokens) ...
            nnz(tokens & seen) nnz(Y) nnz(matched)]);
        fprintf(g,'\n');
        arms={'rank','confidence','terms','combined'};
        coef=[0 0;0 .03;.1 0;.1 .03];
        models=cell(1,4);av=zeros(1,4);
        for k=1:4
            p=base;p.gain=coef(k,1);p.discount=coef(k,2);
            S=mlpc_terms_infer(p,d.X(V,:),raw);
            [p.rule,~,m]=mlpc_calibrate(d.Y(I,:),S,d.Y(V,:));
            av(k)=m.auc_label;models{k}=p;
        end
        assert(isequal(models{1}.rule,z.rule));
        % The four diagnostic arms and all rules are now frozen.
        q=load([tag '_60.mat'],'S','H','count');
        assert(isequal(q.count,sum(d.Y(I,:),1)));
        scores=zeros(numel(T),size(d.Y,2),4);labels=false(size(scores));
        for k=1:4
            p=models{k};[S,H]=mlpc_terms_infer(p,d.X(T,:),q.S);
            if k==1,assert(isequal(S,q.S)&&isequal(H,q.H));end
            scores(:,:,k)=S;labels(:,:,k)=H;
            m=mlpc_metrics(d.Y(T,:),S,H);
            fprintf(f,'%s,%d,%s',block{1},j,arms{k});
            fprintf(f,',%.16g',[p.gain p.discount p.rule.base p.rule.alpha av(k) ...
                m.acc m.auc m.macro m.micro m.auc_label m.valid_labels]);
            fprintf(f,'\n');
        end
        save(fullfile(store,[name '.mat']),'I','V','T','scores','labels','models','arms','-v7');
    end
end
end
