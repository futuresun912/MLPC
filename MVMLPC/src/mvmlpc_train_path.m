function [p,h]=mvmlpc_train_path(X,Y,Q,V,user,refit,usePairs)
%MVMLPC_TRAIN_PATH Fit a frozen predictor with validation-selected transfer.
% [p,h]=mvmlpc_train_path(Xtrain,Ytrain,Xval,Yval,options,false,false)
% [scores,decisions]=mvmlpc_infer(p,Xtest)
% options.format='all' returns p.TT, p.TR, p.CP and matching histories.
% refit (default false) freezes calibration before adding validation rows.
% usePairs (default true) adds a cross-view term when it is nonzero.
if nargin<5,user=struct();end
if nargin<6,refit=false;end
if nargin<7,usePairs=true;end
validateattributes(usePairs,{'logical'},{'scalar'});
validateattributes(refit,{'logical'},{'scalar'});
defaults=struct('transfer','ridge','responseCodes',true,'pressCodes',true,...
    'adaptive',true,'stableCut',true,'gains',[0 128],'tailCoverage',.5,...
    'ridge',2.^(-4:4),'maxIter',4,'fastDesign',true,'fastFit',true,...
    'leanDesign',true,'fastSweep',true);
opts=merge(defaults,user);
allFormats=isfield(opts,'format') && isequal(char(opts.format),'all');
if allFormats,opts.format='TT';end
o=mv_options(opts);
if ~o.pressCodes || ~o.adaptive || ~strcmp(o.part,'both') || o.p~=2 || o.q~=2
    error('MV:path','Use joint p=q=2 PRESS codes with adaptive calibration.');
end
if allFormats,formats={'TT','TR','CP'};else,formats={o.format};end
thin=o.sparseCodes;o.sparseCodes=false;
% Only view transforms and the response design are shared. Each fit resets
% its own seed, selects its own transfer map and calibrates its own rule.
[D,Z]=mv_design(X,Y,Q,o);
features=mv_path_features(D,Z);
p=struct();h=struct();
for j=1:numel(formats)
    f=formats{j};o.format=f;
    [m,trace]=mv_fit_cores(D,o);
    [predictor,choice]=mv_path_select(m,D,Z,V,usePairs,features);
    if ~refit
        p.(f)=predictor;
        if thin
            [~,trace.sparsification]=finish(m,D,choice,features,true);
        end
    end
    trace.selection=choice;
    h.(f)=trace;
end
if refit
    clear D Z m features predictor
    [A,sample]=mv_refit_views(X,Q);
    [D,~]=mv_design(A,[full(double(Y));full(double(V))],sample,o);
    clear A
    features=mv_path_features(D);
    for j=1:numel(formats)
        f=formats{j};o.format=f;
        initial=h.(f);choice=initial.selection;
        o.codeRidge=choice.codeRidge;
        [m,trace]=mv_fit_cores(D,o);
        trace.initial_fit=rmfield(initial,'selection');
        [m,stats]=finish(m,D,choice,features,thin);
        if thin,trace.sparsification=stats;end
        trace.selection=choice;h.(f)=trace;
        predictor=mvmlpc_compile(m,true,true);
        if choice.pairWeight~=0
            basis=mv_pair_basis(m,D);
            basis.offset=choice.pairOffset;basis.weight=choice.pairWeight;
            predictor.pairTerm=basis;
        end
        p.(f)=predictor;
    end
end
if ~allFormats,p=p.(formats{1});h=h.(formats{1});end
end

function [m,stats]=finish(m,D,choice,features,thin)
% Rebuild only the chosen map. Sparsification preserves its moments.
m.opt.codeRidge=choice.codeRidge;
[B,H]=mv_path_targets(m);
B=(1-choice.mix)*B+choice.mix*H;
m.F{end}(1:end-1,:)=B;
m.codeMap=mv_code_fit({[features.K,ones(size(B,1),1)]},B,choice.codeRidge);
m.codeMap.response=features.response;
m.rule=choice.rule;m.gain=choice.gain;
stats=[];
if thin,[m,stats]=mvmlpc_sparse_codes(m,D.Y,D.warm.pressShift);end
end

function a=merge(a,b)
if ~isstruct(b)||~isscalar(b),error('MV:options','Expected one options structure.');end
names=fieldnames(b);
for j=1:numel(names),a.(names{j})=b.(names{j});end
end
