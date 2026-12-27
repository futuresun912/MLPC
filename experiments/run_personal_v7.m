function run_personal_v7(out,names,splits,block,transfer)
%RUN_PERSONAL_V7 Refit all Fig. 4 variants with one common linear recipe.
% setup_mlpc; run_personal_v7('rerun/v7')
% python tools/audit_personal_v7.py --directory rerun/v7
% The three models get the same data, training seed, bounds, budget and
% calibration grid. First V2 linear candidate for every dataset, no search.
% For the additional joint interventions the joint decision rule is frozen.
% A fifth argument opts into the V8 leave-self-out objective.
if nargin<5,transfer=0;end
if nargin<1,out=fullfile('rerun','v7');end
if nargin<2,names={'birds','emotions','genbase','medical','yeast','rcv1s2'};end
if nargin<3,splits=1:5;end
if nargin<4,block='v7';end
if ~exist(out,'dir'),mkdir(out);end
if ischar(names),names={names};end
root=fileparts(fileparts(mfilename('fullpath')));
for key=reshape(names,1,[])
    name=key{1};
    plan=mlpc_shortlist(name);a=plan(1,:);
    assert(a(1)==1 && all(a(7:8)==0));
    data=load(fullfile(root,'data',[name '.mat']),'X','Y');
    file=fullfile(out,['personal_' name '.csv']);
    fid=fopen([file '.tmp'],'w');assert(fid>=0);
    cleanup=onCleanup(@()fclose(fid));
    fprintf(fid,['dataset,block,split,arm,rep,seed,r1,r2,warm,lambda1,lambda2,cap,local_scale,'...
        'iterations,objective_start,objective_end,within_A,within_B,within_C,base,alpha,val_quality,'...
        'map_variation,local_ratio,acc,auc,macro,micro,auc_label,test_n,changed_queries,better_queries,worse_queries\n']);
    for j=reshape(splits,1,[])
        [I,J,T]=v4_split(name,j,block,size(data.X,1));
        opt=struct('r2',10,'warm_lambda',a(2),'lambda1',a(3),'lambda2',a(4),...
            'max_iter',a(5),'local_scale',a(6),'seed',16+j,'penalty','exclusive','p',2,'q',2,'transfer',transfer);
        fit=cell(1,3);history=fit;modes={'joint','global','local'};
        for k=1:3
            opt.mode=modes{k};
            [fit{k},history{k}]=personal_fit_v7(data.X(I,:),data.Y(I,:),data.X(J,:),...
                data.Y(J,:),data.X(T,:),opt);
            fprintf('Fitted %s %s %d %s.\n',name,block,j,opt.mode);
        end
        % Test labels enter only after the three models and rules are fixed.
        Y=full(double(data.Y(T,:)));z=fit{1};
        for k=1:3
            save_row(fid,name,block,j,modes{k},0,opt,fit{k},history{k},Y,fit{k}.score,z.decision);
        end
        save_row(fid,name,block,j,'drop',0,opt,z,history{1},Y,z.drop,z.decision);
        save_row(fid,name,block,j,'pool',0,opt,z,history{1},Y,z.pool,z.decision);
        for rep=1:size(z.random,3)
            save_row(fid,name,block,j,'random',rep,opt,z,history{1},Y,z.random(:,:,rep),z.decision);
        end
        clear fit history z
    end
    clear cleanup
    movefile([file '.tmp'],file,'f');
end
end

function save_row(fid,name,block,j,arm,rep,o,z,h,Y,S,joint)
% Metadata identifies the fit used. Counterfactuals inherit joint metadata.
D=mlpc_decide(S,z.rule); m=mlpc_metrics(Y,S,D);
acc=@(A)sum(Y.*A,2)./max(1,sum(Y|A,2));
gap=acc(joint)-acc(D);
fprintf(fid,'%s,%s,%d,%s,%d',name,block,j,arm,rep);
fprintf(fid,',%.17g',[o.seed,size(Y,2),o.r2,o.warm_lambda,o.lambda1,o.lambda2,o.max_iter,o.local_scale,...
    h.n_iter,h.objective(1),h.objective(end),z.within,z.rule.base,z.rule.alpha,z.quality,...
    z.variation,z.local_ratio,m.acc,m.auc,m.macro,m.micro,m.auc_label,size(Y,1),...
    nnz(any(D~=joint,2)),nnz(gap>0),nnz(gap<0)]);
fprintf(fid,'\n');
end
