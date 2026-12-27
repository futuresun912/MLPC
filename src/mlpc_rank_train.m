function [p,h,selection]=mlpc_rank_train(X,Y,Xval,Yval,options)
%MLPC_RANK_TRAIN Select one constrained estimator and calibrate on validation.
% [p,h,selection]=mlpc_rank_train(X,Y,Xval,Yval,{opts1,opts2});
% Use mlpc_rank_infer(p,Xtest) to score the frozen winner. Refit on the full
% development set only if a separate deployment diagnostic is desired.
if nargin<5,options={struct()};end
if ~iscell(options),options={options};end
if isempty(options) || isempty(Xval) || size(Xval,1)~=size(Yval,1) ||...
        size(Y,2)~=size(Yval,2) || any(Yval(:)~=0 & Yval(:)~=1)
    error('MLPC:shape','Invalid validation set or empty shortlist.');
end
selection.options=options;selection.validation=zeros(size(Yval,1),size(Yval,2),numel(options));
selection.log=zeros(numel(options),8);best=-Inf;
for i=1:numel(options)
    [cand,trace]=mlpc_rank_fit(X,Y,options{i});
    scores=mlpc_rank_infer(cand,Xval);
    [rule,~,m]=mlpc_calibrate(full(Y),scores,Yval);
    a=m.auc_label;
    if ~isfinite(a),a=m.auc;end
    quality=(m.acc+m.auc+m.macro+m.micro+2*a)/6;
    selection.validation(:,:,i)=scores;
    selection.log(i,:)=[rule.base rule.alpha m.acc m.auc m.macro m.micro m.auc_label quality];
    if quality>best
        p=cand;h=trace;p.rule=rule;p.quality=quality;selection.choice=i;best=quality;
    end
    clear cand trace
end
end
