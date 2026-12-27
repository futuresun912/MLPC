function run_ablations(out)
%RUN_ABLATIONS Paired model comparisons (Fig. 4, Table IV) and Fig. 5.
% Run from MATLAB/Octave with this directory on the path. Writes one row per
% fitted model to results/ablations.csv and results/sparsity.csv.
% The common fixed setting is a diagnostic, not the paper's full grid search.
% Every fitted model has its own validation-only decision calibration.
root = fileparts(fileparts(mfilename('fullpath')));
if nargin<1, out=fullfile(root,'results'); end
if ~exist(out,'dir'), mkdir(out); end
ab = open_results(fullfile(out,'ablations.csv'));
closeAb = onCleanup(@() fclose(ab)); %#ok<NASGU>
sp = open_results(fullfile(out,'sparsity.csv'));
closeSp = onCleanup(@() fclose(sp)); %#ok<NASGU>
for name = {'birds','emotions','genbase'}
    dataset = name{1};
    data = load(fullfile(root,'data',[dataset '.mat']),'X','Y');
    X = data.X; Y = full(double(data.Y)); n = size(X,1);
    splits = dlmread(fullfile(root,'protocol',[dataset '.csv']),',');
    if ~isequal(size(splits),[n,5]) || ~isequal(sort(splits,1),repmat((1:n)',1,5))
        error('MLPC:protocol','Expected five saved permutations of %d samples.',n);
    end
    for split = 1:5
        elapsed = tic;
        idx = splits(:,split); a = round(.6*n); b = round(.8*n);
        I = idx(1:a); V = idx(a+1:b); T = idx(b+1:end);
        f = struct('bias',1,'text',issparse(X),'transform',1);
        alpha = 100;
        if f.text, f.bias = .1; alpha = .25; end
        [d.train,N,f] = mlpc_features(X(I,:),f);
        [d.val,d.valN] = mlpc_features(X(V,:),f);
        [d.test,d.testN] = mlpc_features(X(T,:),f);
        d.Ytrain = Y(I,:); d.Yval = Y(V,:); d.Ytest = Y(T,:);
        base = struct('r1',size(Y,2),'r2',10,'lambda1',.1,'lambda2',.1,...
             'mode','joint','penalty','exclusive','p',2,'q',2,'max_iter',100,...
             'tol',1e-4,'warm_lambda',alpha,'neighbor_x',N,'seed',17);
        for variant = {'joint','global','local','ridge','p21','p12','p11'}
            opt = base;
            switch variant{1}
                case {'global','local'}, opt.mode = variant{1};
                case 'ridge', opt.penalty = 'ridge';
                case 'p21', opt.q = 1;
                case 'p12', opt.p = 1;
                case 'p11', opt.p = 1; opt.q = 1;
            end
            evaluate(ab,dataset,split,variant{1},opt,d);
        end
        if strcmp(dataset,'emotions')
            % Figure 5 counts exact zeros in effective A. No epsilon cut-off.
            opt = base; opt.r1 = 4; opt.r2 = 30;
            for lambda = 10.^(-4:4)
                opt.lambda1 = lambda; opt.lambda2 = lambda;
                for penalty = {'exclusive','ridge'}
                    opt.penalty = penalty{1};
                    evaluate(sp,dataset,split,penalty{1},opt,d);
                end
            end
        end
        fprintf('%s, split %d/5 completed in %.2fs\n',dataset,split,toc(elapsed));
    end
end
end

function fid = open_results(file)
fid = fopen(file,'w');
if fid<0, error('MLPC:file','Cannot open %s for writing.',file); end
fprintf(fid,['dataset,split,variant,mode,penalty,p,q,r1,r2,lambda1,lambda2,seed,' ...
    'acc,auc,macro,micro,auc_label,auc_example_valid,zero_A,zero_B,zero_C,' ...
    'group_zero_A,group_zero_B,group_zero_C,threshold_base,threshold_alpha,' ...
    'validation_score,objective_initial,objective_final,relative_change,' ...
    'n_iter,status,fit_seconds,backtracks,zero_predictor\n']);
end

function evaluate(fid,dataset,split,variant,opt,d)
[m,h] = mlpc_fit(d.train,d.Ytrain,opt);
if ~all(isfinite(h.objective)) || any(diff(h.objective)>1e-10*max(1,h.objective(1:end-1)))
    error('MLPC:descent','Invalid objective in %s split %d %s.',dataset,split,variant);
end
val = mlpc_predict(m,d.val,d.valN,5);
[rule,quality] = mlpc_calibrate(d.Ytrain,val,d.Yval);
scores = mlpc_predict(m,d.test,d.testN,5);
z = mlpc_metrics(d.Ytest,scores,mlpc_decide(scores,rule));
pars = [opt.p,opt.q,opt.r1,opt.r2,opt.lambda1,opt.lambda2,opt.seed];
metrics = [z.acc,z.auc,z.macro,z.micro,z.auc_label,z.auc_example_valid];
cores = {m.A,m.B,m.C};
zerosPerEntry = cellfun(@(v) mean(v(:)==0),cores);
zerosPerGroup = cellfun(@(v) mean(all(v==0,2)),cores);
rel = abs(h.objective(end)-h.objective(end-1))/max(eps,h.objective(end-1));
stats = [rule.base,rule.alpha,quality,h.objective(1),h.objective(end),rel];
fprintf(fid,'%s,%d,%s,%s,%s',dataset,split,variant,opt.mode,opt.penalty);
fprintf(fid,',%.12g',[pars,metrics,zerosPerEntry,zerosPerGroup,stats]);
fprintf(fid,',%d,%s,%.8g,%d,%d\n',h.n_iter,h.status,h.seconds,h.backtracks,~any(scores(:)));
end
