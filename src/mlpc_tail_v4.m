function [p,h,raw]=mlpc_tail_v4(X,Y,Q,V,seed)
%MLPC_TAIL_V4 Sparse rank TT with a low-score token association correction.
% This extension consumes binary term presence, no class or token names.
% The two TT candidates and validation selection are shared with V3.
if nargin<5,seed=17;end
if ~issparse(X)||size(X,1)~=size(Y,1)||any(Y(:)~=0 & Y(:)~=1)
    error('MLPC:tail','Provide sparse document rows and aligned binary labels.');
end
plan={struct('exponent',.5,'warm_lambda',1,'weight',1,'gain',1,'max_iter',2,'seed',seed),...
      struct('exponent',1,'warm_lambda',1,'weight',1,'gain',.5,'max_iter',3,'seed',seed)};
[p,h,pool]=mlpc_rank_train(X,Y,Q,V,plan);
p=mlpc_tail_v4_terms(p,X,Y);
h.rank_rule=p.rule;h.log=pool.log;h.choice=pool.choice;
raw=pool.validation(:,:,pool.choice);
adjusted=mlpc_tail_v4_adjust(p,Q,raw);
[p.rule,~,z]=mlpc_calibrate(Y,adjusted,V);
auc=z.auc_label;if ~isfinite(auc),auc=z.auc;end
p.quality=(z.acc+z.auc+z.macro+z.micro+2*auc)/6;
end
