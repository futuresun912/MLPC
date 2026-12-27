function run_rank_v3(out,names,modes,blocks)
%RUN_RANK_V3 Ranking diagnostics for datasets below Table III by label AUC.
%   setup_mlpc; run_rank_v3('rerun/v3')
% The primary estimator uses 60% training, 20% calibration and 20% test.
% A separate development-set refit retains the exact frozen threshold.
% The fresh block is a holdout sensitivity check under identical rules:
% run_rank_v3('rerun/v3',{'genbase','medical','yeast'},{'joint'},{'fresh'})
root=fileparts(fileparts(mfilename('fullpath')));
if nargin<1,out=fullfile(root,'results','v3');end
if nargin<2,names={'genbase','medical','yeast'};end
if nargin<3,modes={'joint','global'};end
if nargin<4,blocks={'main','extra'};end
store=fullfile(out,'predictions','rank');
if ~exist(store,'dir'),mkdir(store);end
for key=names
    name=key{1};assert(any(strcmp(name,{'genbase','medical','yeast'})));
    data=load(fullfile(root,'data',[name '.mat']),'X','Y');n=size(data.X,1);
    a=round(.6*n);b=round(.8*n);
    for mode=modes
        for block=blocks
            folder=fullfile(root,'protocol');
            assert(any(strcmp(block{1},{'main','extra','fresh'})));
            if ~strcmp(block{1},'main'),folder=fullfile(folder,block{1});end
            P=dlmread(fullfile(folder,[name '.csv']),',');
            assert(isequal(sort(P,1),repmat((1:n)',1,5)));
            stem=sprintf('rank_%s_%s_%s',name,mode{1},block{1});
            path=fullfile(out,[stem '.csv']);
            f=fopen([path '.tmp'],'w');assert(f>=0);cleanup=onCleanup(@()fclose(f));
            fprintf(f,['dataset,mode,block,split,train_pct,choice,val_quality,base,alpha,' ...
                'acc,auc,macro,micro,auc_label,auc_example_valid,valid_labels,unseen_valid,' ...
                'zero_A,zero_B,zero_C,within_A,within_B,within_C,max_increase,iterations,fit_s,predict_s\n']);
            for j=1:5
                I=P(1:a,j);V=P(a+1:b,j);T=P(b+1:end,j);
                plan=rank_shortlist_v3(name,mode{1},16+j);
                ticFit=tic;
                [p,h,selection]=mlpc_rank_train(data.X(I,:),data.Y(I,:),data.X(V,:),data.Y(V,:),plan);
                elapsed=toc(ticFit);
                % Freeze all configuration and numerical thresholds before
                % the optional 80% development fit and both test evaluations.
                rule=p.rule;cfg=p.options;quality=p.quality;
                ticFit=tic;
                [q,g]=mlpc_rank_fit(data.X([I;V],:),data.Y([I;V],:),cfg);
                q.rule=rule;elapsed2=toc(ticFit);
                tag=fullfile(store,sprintf('%s_%d',stem,j));
                save([tag '_validation.mat'],'selection','I','V','T','rule','cfg','-v7');
                for pct=[60,80]
                    if pct==80,p=q;h=g;elapsed=elapsed2;end
                    t=tic;[S,H,parts]=mlpc_rank_infer(p,data.X(T,:));dt=toc(t);
                    Y=full(double(data.Y(T,:)));
                    m=mlpc_metrics(Y,S,H);valid=any(Y,1)&~all(Y,1);
                    count=p.count;u=sum(valid&(count==0));
                    A=p.model.A;B=p.model.B;C=p.model.C;
                    sizes=[size(A);size(B);size(C)];
                    occupied={full(sum(A~=0,2)),full(sum(B~=0,2)),full(sum(C~=0,2))};
                    nn=cellfun(@sum,occupied)';active=cellfun(@nnz,occupied)';
                    z=1-nn./prod(sizes,2);within=1-nn./max(1,active.*sizes(:,2));
                    assert(all(within+1e-12>=[.75;2/3;.75]));
                    objective=h.objective;rise=max([0;diff(objective)]);
                    assert(all(isfinite(S(:))) && all(isfinite(objective)) && rise<=1e-10*max(1,objective(1)));
                    fprintf(f,'%s,%s,%s,%d,%d,%d',name,mode{1},block{1},j,pct,selection.choice);
                    fprintf(f,',%.16g',[quality rule.base rule.alpha m.acc m.auc m.macro m.micro ...
                        m.auc_label m.auc_example_valid m.valid_labels u z' within' rise h.n_iter elapsed dt]);
                    fprintf(f,'\n');
                    save(sprintf('%s_%d.mat',tag,pct),'S','H','count','sizes','occupied','objective','parts','-v7');
                end
                fprintf('%s split %d completed.\n',stem,j);
                clear p q h g A B C parts selection
            end
            clear cleanup
            movefile([path '.tmp'],path,'f');
        end
    end
end
end
