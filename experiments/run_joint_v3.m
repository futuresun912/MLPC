function run_joint_v3(out,block,splits)
%RUN_JOINT_V3 Test residual personalization on the three Fig. 4 datasets.
% V2 joint/global/local get independent selection on the same shortlists.
% V3 fixed and adaptive share the selected global fit and its thresholds.
% All five predictors are frozen before the first test-label access.
root=fileparts(fileparts(mfilename('fullpath')));
if nargin<1,out=fullfile(root,'results','v3');end
if nargin<2,block='main';end
if nargin<3,splits=1:5;end
folder=fullfile(out,'predictions','joint');if ~exist(folder,'dir'),mkdir(folder);end
assert(ismember(block,{'main','extra','fresh'}));
prot=fullfile(root,'protocol');if ~strcmp(block,'main'),prot=fullfile(prot,block);end
file=fullfile(out,['joint_' block '.csv']);
f=fopen([file '.tmp'],'w');assert(f>=0);cleanup=onCleanup(@()fclose(f));
fprintf(f,['dataset,split,method,base_id,gain,smooth,choice,quality,base,alpha,acc,auc,macro,micro,auc_label,' ...
    'within_A,within_B,within_C,local_ratio,local_rms,shuffled_auc,shuffled_sd\n']);
old=rng;restore=onCleanup(@()rng(old)); %#ok<NASGU>
for key={'birds','emotions','genbase'}
    ds=key{1};data=load(fullfile(root,'data',[ds '.mat']),'X','Y');
    P=dlmread(fullfile(prot,[ds '.csv']),',');n=size(data.X,1);
    assert(isequal(sort(P,1),repmat((1:n)',1,5)));
    a=round(.6*n);b=round(.8*n);plan=mlpc_shortlist(ds);
    methods={'global','local','joint','fixed','adaptive'};
    for j=splits
        I=P(1:a,j);J=P(a+1:b,j);T=P(b+1:end,j);
        X=data.X(I,:);Y=data.Y(I,:);Q=data.X(J,:);V=data.Y(J,:);
        pipes=cell(1,5);ids=zeros(1,5);grid=zeros(size(plan,1),3);
        for k=1:3
            [pipes{k},ids(k),grid(:,k)]=tune(X,Y,Q,V,plan,methods{k},j);
        end
        [pipes{5},h,pipes{4}]=mlpc_residual_train(pipes{1},X,Y,Q,V);
        ids(4:5)=ids(1);test=data.X(T,:);truth=data.Y(T,:);
        pred=struct();
        for k=1:5
            p=pipes{k};m=p.model;
            [S,H,parts]=mlpc_sparse_infer(p,test);z=mlpc_metrics(truth,S,H);
            gain=NaN;smooth=NaN;choice=0;
            if k>=4,gain=p.local_gain;smooth=p.smooth;end
            if k==5,choice=h.choice;end
            core={m.A,m.B,m.C};occ=cellfun(@(u)full(sum(u~=0,2)),core,'UniformOutput',false);
            widths=cellfun(@(u)size(u,2),core);
            zerosIn=1-cellfun(@sum,occ)./max(1,widths.*cellfun(@nnz,occ));
            assert(all(zerosIn>=[.75 2/3 .75]-1e-12));
            D=parts.local;D(:,p.unseen)=0;
            if k>=4
                assert(norm(S-D-pred.global.S,'fro')<1e-9*max(1,norm(S,'fro')));
            end
            shuffle=NaN;
            if k>=4
                rng(1000+j,'twister');shuffle=zeros(20,1);temp=p;
                for u=1:20
                    temp.model.B(1:m.n,:)=m.B(randperm(m.n),:);
                    shuf=mlpc_sparse_infer(temp,test);
                    q=mlpc_metrics(truth,shuf);shuffle(u)=q.auc;
                end
            end
            pred.(methods{k})=struct('S',S,'H',H,'D',D,'rule',p.rule,'occ',{occ},'widths',widths,'shuffle',shuffle);
            fprintf(f,'%s,%d,%s',ds,j,methods{k});
            fprintf(f,',%.16g',[ids(k) gain smooth choice p.quality p.rule.base p.rule.alpha ...
                z.acc z.auc z.macro z.micro z.auc_label zerosIn norm(D,'fro')/max(eps,norm(S,'fro')) ...
                norm(D,'fro')/sqrt(numel(D)) mean(shuffle) std(shuffle)]);
            fprintf(f,'\n');
        end
        save(fullfile(folder,sprintf('%s_%s_%d.mat',block,ds,j)),'I','J','T','grid','ids','h','pred','plan','-v7');
        fprintf('%s %s %d complete.\n',block,ds,j);
    end
end
clear cleanup
movefile([file '.tmp'],file,'f');
end

function [best,id,values]=tune(X,Y,Q,V,plan,mode,j)
score=-Inf;values=zeros(size(plan,1),1);
for idx=1:size(plan,1)
    a=plan(idx,:);
    opt=struct('map',a(1),'warm_lambda',a(2),'lambda1',a(3),'lambda2',a(4),'max_iter',a(5),...
        'local_scale',a(6),'cold',logical(a(7)),'seed',16+j,'gamma',a(9),'mode',mode);
    p=mlpc_sparse_train(X,Y,Q,V,opt);values(idx)=p.quality;
    if p.quality>score,best=p;id=idx;score=p.quality;end
end
end
