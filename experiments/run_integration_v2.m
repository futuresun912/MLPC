function run_integration_v2(out)
%RUN_INTEGRATION_V2 Independently validation-tuned integration controls.
%   setup_mlpc; run_integration_v2
%   run_integration_v2('rerun/v2')
%
% On every split, each of four variants gets all six linear candidates of
% run_experiments, 100 iterations per fit and a fresh validation calibration.
% The six val_score_N columns allow the first-max rule to be checked directly.
% Every test metric in a row comes from one frozen model and decision rule.
% Shared test rows within a split allow paired comparisons. Repetitions can
% overlap, so do not interpret these as five independent observations.

root=fileparts(fileparts(mfilename('fullpath')));
if nargin<1, out=fullfile(root,'results','v2'); end
if ~exist(out,'dir'), mkdir(out); end
file=fullfile(out,'integration.csv');
fid=fopen([file '.tmp'],'wt');
if fid<0, error('MLPC:output','Cannot open %s.tmp.',file); end
cleanup=onCleanup(@() fclose(fid));
fprintf(fid,['dataset,split,variant,mode,penalty,seed,candidate,r1,r2,lambda1,lambda2,warm_lambda,' ...
    'limit,iterations,status,base,exponent,val_score,acc,auc,macro,micro,auc_label,' ...
    'auc_example_valid,exact,zero_A,zero_B,zero_C,local_ratio,train_n,val_n,test_n,' ...
    'objective_initial,objective_final,max_increase,fit_s,search_s,predict_s,' ...
    'val_score_1,val_score_2,val_score_3,val_score_4,val_score_5,val_score_6\n']);
variants={'joint','global','local','ridge'};
for dataset={'birds','emotions','genbase'}
    name=dataset{1};
    data=load(fullfile(root,'data',[name '.mat']),'X','Y');
    X=data.X; Y=full(double(data.Y)); clear data
    P=dlmread(fullfile(root,'protocol',[name '.csv']),',');
    n=size(X,1); a=round(.6*n); b=round(.8*n);
    assert(size(Y,1)==n && isequal(sort(P,1),repmat((1:n)',1,5)));
    c=shortlist(name,size(Y,2));
    for j=1:5
        stamp=tic; I=P(1:a,j); V=P(a+1:b,j); T=P(b+1:end,j);
        state=struct('bias',1,'text',issparse(X),'transform',1);
        if state.text, state.bias=.1; end
        [Z,N,state]=mlpc_features(X(I,:),state);
        [Q,NV]=mlpc_features(X(V,:),state);
        winners=cell(1,numel(variants));
        for k=1:numel(variants)
            winners{k}=tune(Z,N,Y(I,:),Q,NV,Y(V,:),c,variants{k},16+j);
        end
        % Access held-out rows only after every variant's choice is final.
        [Q,NT]=mlpc_features(X(T,:),state);
        for k=1:numel(variants)
            evaluate(fid,name,j,variants{k},winners{k},Q,NT,Y(T,:),numel(V));
        end
        fprintf('Integration %s split %d/5, %d fits, %.1f s\n',name,j, ...
                size(c,1)*numel(variants),toc(stamp));
    end
end
clear cleanup
movefile([file '.tmp'],file,'f');
end

function c=shortlist(name,L)
% The original linear shortlist, in its original order. Columns are
% r1, r2, lambda1, lambda2, ridge warm-start strength.
if strcmp(name,'genbase')
    c=[L 10 .001 .001 .25; L 10 .01 .1 .05; L 10 .1 .1 .25; ...
       L 20 .001 .01 .025; L 10 .0001 .001 .01; L 10 .01 .01 1];
else
    c=[L 10 .001 .001 100; L 10 .01 .1 100; L 10 .1 .1 250; ...
       round(.8*L) 10 .01 .1 50; L 20 .01 1 50; L 10 .1 1 500];
end
end

function best=tune(Z,N,Y,Q,NV,V,c,variant,seed)
stamp=tic;
mode=variant; penalty='exclusive';
if strcmp(variant,'ridge'), mode='joint'; penalty='ridge'; end
best=struct('score',-inf);
values=zeros(1,size(c,1));
for i=1:size(c,1)
    opt=struct('r1',c(i,1),'r2',c(i,2),'lambda1',c(i,3),'lambda2',c(i,4), ...
        'warm_lambda',c(i,5),'max_iter',100,'tol',1e-4,'p',2,'q',2, ...
        'neighbor_x',N,'mode',mode,'penalty',penalty,'seed',seed);
    [m,h]=mlpc_fit(Z,Y,opt);
    assert(all(isfinite(h.objective)) && ...
        all(diff(h.objective)<=1e-10*max(1,h.objective(1:end-1))));
    val=mlpc_predict(m,Q,NV,5);
    [rule,quality]=mlpc_calibrate(Y,val,V);
    assert(isfinite(quality));
    values(i)=quality;
    if quality>best.score
        best=struct('model',m,'history',h,'rule',rule,'score',quality,'candidate',i);
    end
end
[~,first]=max(values);
assert(first==best.candidate);
best.values=values;
best.seconds=toc(stamp);
end

function evaluate(fid,name,j,variant,w,Q,NT,Ytest,nv)
m=w.model; o=m.opt; h=w.history; rule=w.rule;
stamp=tic;
[S,parts]=mlpc_predict(m,Q,NT,5);
H=mlpc_decide(S,rule); seconds=toc(stamp);
if strcmp(variant,'global'), assert(~any(parts.local(:))); end
if strcmp(variant,'local'), assert(~any(parts.globalScores(:))); end
z=mlpc_metrics(Ytest,S,H);
metrics=[z.acc,z.auc,z.macro,z.micro,z.auc_label,z.auc_example_valid,z.exact];
zerosAt=cellfun(@(a) mean(a(:)==0),{m.A,m.B,m.C});
ratio=norm(parts.local,'fro')/max(eps,norm(S,'fro'));
stats=[h.objective(1),h.objective(end),max([0;diff(h.objective)]),h.seconds,w.seconds,seconds];
fprintf(fid,'%s,%d,%s,%s,%s,%d,%d,%d,%d,%.12g,%.12g,%.12g,%d,%d,%s', ...
    name,j,variant,o.mode,o.penalty,o.seed,w.candidate,o.r1,o.r2, ...
    o.lambda1,o.lambda2,o.warm_lambda,o.max_iter,h.n_iter,h.status);
fprintf(fid,',%.17g',[rule.base,rule.alpha,w.score,metrics,zerosAt,ratio,m.n,nv,size(Ytest,1),stats,w.values]);
fprintf(fid,'\n');
end
