function run_experiments(name,outdir,splits)
%RUN_EXPERIMENTS Independently fit each of the five fixed Table III splits.
% run_experiments, run_experiments('emotions'), or
% run_experiments('genbase','results/myrun',1:2).
% Each CSV holds one complete split. See tools/summarize.py to aggregate.
if nargin<2, outdir=fullfile('results','main'); end
if nargin<3, splits=1:5; end
names={'birds','emotions','genbase','medical','rcv1s2','yeast'};
if nargin<1||isempty(name)
    for d=1:numel(names), run_experiments(names{d},outdir,splits); end
    return
end
assert(any(strcmp(name,names)) && all(ismember(splits,1:5)));
root=fileparts(fileparts(mfilename('fullpath')));
data=load(fullfile(root,'data',[name '.mat']),'X','Y');
X=data.X; Y=full(double(data.Y)); clear data
P=dlmread(fullfile(root,'protocol',[name '.csv']),',');
n=size(X,1); l=size(Y,2); a=round(n*.6); b=round(n*.8);
assert(isequal(sort(P,1),repmat((1:n)',1,5)) && size(Y,1)==n);
if ~exist(outdir,'dir'), mkdir(outdir); end
audit=fullfile(outdir,'predictions');
if ~exist(audit,'dir'), mkdir(audit); end
[candidates,limit]=recipe(name,l);
for j=splits(:)'
    train=P(1:a,j); val=P(a+1:b,j); test=P(b+1:end,j);
    tag=sprintf('%s_%d',name,j); stamp=tic;
    [linear,expanded,log]=select(X(train,:),Y(train,:),X(val,:),Y(val,:),candidates,limit,16+j);
    search_s=toc(stamp);
    % Test features and targets enter evaluation only after BOTH choices freeze.
    file=fullfile(outdir,[tag '.csv']); f=fopen([file '.tmp'],'wt');
    assert(f>=0); cleanup=onCleanup(@()fclose(f));
    fprintf(f,['dataset,split,track,candidate,map,r1,r2,lambda1,lambda2,warm_lambda,limit,iterations,status,base,exponent,val_score,' ...
        'acc,auc,macro,micro,auc_label,auc_example_valid,valid_labels,valid_examples,exact,zero_A,zero_B,zero_C,local_ratio,' ...
        'parameters,full_parameters,active_d,train_n,test_n,objective_initial,objective_final,max_increase,fit_s,search_s,predict_s\n']);
    tracks={'linear','extended'};
    for k=1:2
        if k==1, winner=linear; else, winner=expanded; end
        track=tracks{k}; m=winner.m; h=winner.h; rule=winner.rule; p=winner.p; o=m.opt;
        if k==1 || expanded.index~=linear.index
            timer=tic; [Q,NQ]=mlpc_features(X(test,:),p);
            [S,parts]=mlpc_predict(m,Q,NQ,5); H=mlpc_decide(S,rule); predict_s=toc(timer);
            score=mlpc_metrics(Y(test,:),S,H);
        end
        z=@(W)nnz(W==0)/numel(W); local_ratio=norm(parts.local,'fro')/max(eps,norm(S,'fro'));
        fprintf(f,'%s,%d,%s,%d,%d,%d,%d,%.12g,%.12g,%.12g,%d,%d,%s',name,j,track,winner.index,p.transform,...
            o.r1,o.r2,o.lambda1,o.lambda2,o.warm_lambda,limit,h.n_iter,h.status);
        fprintf(f,',%.15g',[rule.base,rule.alpha,winner.value,score.acc,score.auc,score.macro,score.micro,...
            score.auc_label,score.auc_example_valid,score.valid_labels,score.valid_examples,score.exact,...
            z(m.A),z(m.B),z(m.C),local_ratio,numel(m.A)+numel(m.B)+numel(m.C),...
            l*m.d*(m.n+1),m.d,m.n,numel(test),h.objective(1),h.objective(end),max([0;diff(h.objective)]),...
            h.seconds,search_s,predict_s]);
        fprintf(f,'\n');
        objective=h.objective; local_scores=parts.local; choice=winner.index; %#ok<NASGU>
        save(fullfile(audit,[tag '_' track '.mat']),'train','val','test','S','H','rule','objective','local_scores','choice','-v7');
    end
    clear cleanup
    dlmwrite(fullfile(outdir,[tag '_validation.csv']),log,'precision','%.15g');
    movefile([file '.tmp'],file,'f');
    fprintf('Completed %s in %.1f s. Linear choice %d, expanded choice %d.\n',tag,toc(stamp),linear.index,expanded.index);
    clear linear expanded m winner parts
end
end

function [linear,expanded,log]=select(X,Y,Q,V,candidates,limit,seed)
linear=struct('value',-Inf); expanded=linear;
log=zeros(size(candidates,1),16);
for i=1:size(candidates,1)
    c=candidates(i,:);
    p=struct('bias',1,'text',issparse(X),'transform',c(1));
    if p.text, p.bias=.1; end
    [Z,N,p]=mlpc_features(X,p); [F,NV]=mlpc_features(Q,p);
    o=struct('r1',c(2),'r2',c(3),'lambda1',c(4),'lambda2',c(5),'max_iter',limit,...
             'warm_lambda',c(6),'neighbor_x',N,'seed',seed);
    [m,h]=mlpc_fit(Z,Y,o);
    Sv=mlpc_predict(m,F,NV,5);
    [rule,value,mv]=mlpc_calibrate(Y,Sv,V);
    log(i,:)=[i,c,rule.base,rule.alpha,mv.acc,mv.auc,mv.macro,mv.micro,value,h.n_iter,h.seconds];
    if value>expanded.value || (c(1)==1 && value>linear.value)
        best=struct('m',m,'h',h,'rule',rule,'p',p,'value',value,'index',i);
        if c(1)==1 && value>linear.value, linear=best; end
        if value>expanded.value, expanded=best; end
    end
end
end

function [c,limit]=recipe(name,l)
% Fixed resource-aware shortlist. Columns: transform,r1,r2,lambda1,lambda2,warm.
% The first track uses only transform 1. The extended search also permits 2.
limit=100;
switch name
case 'rcv1s2'
    c=[1 round(.6*l) 10 .01 .01 .25]; limit=8;
case 'medical'
    c=[1 l 10 .001 .001 .25;1 l 10 .01 .1 .5;1 l 10 .1 .1 .1]; limit=36;
case 'genbase'
    c=[1 l 10 .001 .001 .25;1 l 10 .01 .1 .05;1 l 10 .1 .1 .25;...
       1 l 20 .001 .01 .025;1 l 10 .0001 .001 .01;1 l 10 .01 .01 1];
otherwise
    c=[1 l 10 .001 .001 100;1 l 10 .01 .1 100;1 l 10 .1 .1 250;...
       1 round(.8*l) 10 .01 .1 50;1 l 20 .01 1 50;1 l 10 .1 1 500;...
       2 l 10 .001 .001 .1;2 l 10 .01 .1 .3;2 l 10 .1 .1 .05];
end
end
