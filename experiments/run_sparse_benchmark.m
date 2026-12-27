function [best,summary]=run_sparse_benchmark(name,splits,out,control,protocol)
%RUN_SPARSE_BENCHMARK Fit V2 on the original five fixed partitions.
% setup_mlpc; run_sparse_benchmark
% [pipeline,metrics]=run_sparse_benchmark('emotions',1,'rerun/v2');
% Returned pipeline is the last split's data-only validation winner.
root=fileparts(fileparts(mfilename('fullpath')));
if nargin<3, out=fullfile(root,'results','v2'); end
if nargin<2, splits=1:5; end
if nargin<4, control='joint';end
if nargin<5, protocol=fullfile(root,'protocol');end
assert(any(strcmp(control,{'joint','global','local','ridge','p21','p12','p11'})));
datasets={'birds','emotions','genbase','medical','rcv1s2','yeast'};
if nargin<1||isempty(name)
    for j=1:numel(datasets)
        [best,summary]=run_sparse_benchmark(datasets{j},splits,out,control,protocol);
    end
    if nargout==0,clear best;end
    return
end
assert(any(strcmp(name,datasets))&&all(ismember(splits,1:5))&&~isempty(splits));
if ~exist(out,'dir'),mkdir(out);end
store=fullfile(out,'predictions');
if ~exist(store,'dir'),mkdir(store);end
data=load(fullfile(root,'data',[name '.mat']),'X','Y');
P=dlmread(fullfile(protocol,[name '.csv']),',');
n=size(data.X,1);a=round(.6*n);b=round(.8*n);
assert(isequal(sort(P,1),repmat((1:n)',1,5)));
plan=mlpc_shortlist(name);
file=fullfile(out,[name '.csv']);
f=fopen([file '.tmp'],'w');assert(f>=0);closeF=onCleanup(@()fclose(f));
fprintf(f,['dataset,split,track,choice,map,warm,lambda1,lambda2,limit,local_scale,cold,term_weight,gamma,'...
    'val_quality,base,alpha,acc,auc,macro,micro,auc_label,auc_example_valid,'...
    'zero_A,zero_B,zero_C,within_A,within_B,within_C,empty_A,empty_B,empty_C,'...
    'local_norm_ratio,nnz,total,iterations,first,last,max_increase,fit_seconds,predict_seconds,search_seconds\n']);
for j=splits(:)'
    train=P(1:a,j);val=P(a+1:b,j);test=P(b+1:end,j);
    seed=16+j;timer=tic;
    [wins,selection_log,validation_scores]=choose(data.X(train,:),data.Y(train,:),...
        data.X(val,:),data.Y(val,:),plan,seed,control);
    elapsed=toc(timer);
    % No test labels are accessed before freezing all validation winners.
    tracks={'linear','sparse','terms'};
    if isempty(wins{3}),tracks=tracks(1:2);end
    tag=sprintf('%s_%d',name,j);
    save(fullfile(store,[tag '_validation.mat']),'train','val','test','plan','selection_log','validation_scores','-v7');
    for k=1:numel(tracks)
        entry=wins{k};pipe=entry.pipe;h=entry.history;choice=entry.idx;
        if k==1||choice~=wins{k-1}.idx
            timer=tic;[S,H,parts]=mlpc_sparse_infer(pipe,data.X(test,:));pred=toc(timer);
            m=mlpc_metrics(data.Y(test,:),S,H);
        end
        if k==2,best=pipe;summary=m;end
        M=pipe.model;rule=pipe.rule; objective=h.objective;
        sizes=[size(M.A);size(M.B);size(M.C)];counts=zeros(3,1);empty=counts;
        keys={'A','B','C'};
        for u=1:3
            Xc=M.(keys{u});counts(u)=nnz(Xc);empty(u)=sum(~any(Xc,2));
        end
        z=1-counts./prod(sizes,2);within=1-counts./max(1,(sizes(:,1)-empty).*sizes(:,2));
        assert(all(z+1e-12>=[.75;2/3;.75])&&all(within+1e-12>=[.75;2/3;.75]));
        ratio=norm(parts.local,'fro')/max(eps,norm(S,'fro'));
        fprintf(f,'%s,%d,%s,%d',name,j,tracks{k},choice);
        fprintf(f,',%.16g',[plan(choice,:) pipe.quality rule.base rule.alpha m.acc m.auc m.macro m.micro ...
            m.auc_label m.auc_example_valid z' within' (empty./sizes(:,1))' ratio sum(counts) sum(prod(sizes,2)) ...
            h.n_iter objective(1) objective(end) max([0;diff(objective)]) h.seconds pred elapsed]);
        fprintf(f,'\n');
        % The A/B/C dimensions and nonzero counts per row are
        % saved for auditing. No original feature or label matrix is copied.
        occupied_A=full(sum(M.A~=0,2));occupied_B=full(sum(M.B~=0,2));occupied_C=full(sum(M.C~=0,2));
        local=parts.local;offset=parts.offset;global_scores=parts.globalScores;
        save(fullfile(store,[tag '_' tracks{k} '.mat']),'S','H','local','offset','global_scores',...
           'choice','rule','objective','sizes','counts','occupied_A','occupied_B','occupied_C','-v7');
        clear M pipe entry Xc
    end
    fprintf('%s %d validation selected candidate %d of %d (%.1f s).\n',name,j,wins{2}.idx,size(plan,1),elapsed);
    clear wins parts validation_scores
    if j~=splits(end),clear best;end
end
clear closeF
movefile([file '.tmp'],file,'f');
if nargout==0,clear best;end
end

function [wins,log,Sv]=choose(X,Y,Q,V,c,seed,control)
wins=cell(1,3);value=-inf(1,3);log=zeros(size(c,1),9);Sv=zeros(size(V,1),size(V,2),size(c,1));
for i=1:size(c,1)
    a=c(i,:);
    o=struct('map',a(1),'warm_lambda',a(2),'lambda1',a(3),'lambda2',a(4),...
       'max_iter',a(5),'local_scale',a(6),'cold',logical(a(7)),'seed',seed,'gamma',a(9));
    if strcmp(control,'ridge')
        o.penalty='ridge';
    elseif control(1)=='p'
        o.p=str2double(control(2));o.q=str2double(control(3));
    else
        o.mode=control;
    end
    if a(8)>0,o.prior=a(8)*mlpc_term_prior();end
    [p,h,m,S]=mlpc_sparse_train(X,Y,Q,V,o);
    Sv(:,:,i)=S;
    log(i,:)=[p.rule.base p.rule.alpha m.acc m.auc m.macro m.micro m.auc_label p.quality h.n_iter];
    eligible=[a(1)==1 && a(7)==0 && a(8)==0, a(8)==0, a(8)>0];
    for k=find(eligible & p.quality>value)
        wins{k}=struct('pipe',p,'history',h,'idx',i);value(k)=p.quality;
    end
end
end
