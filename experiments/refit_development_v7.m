function refit_development_v7(out,names,blocks,splits)
%REFIT_DEVELOPMENT_V7 Use selected hyperparameters and frozen thresholds.
% Never include these 80% refits in the Table III results.
if nargin<1,out=fullfile('rerun','v7');end
if nargin<2,names={'medical','yeast'};end
if nargin<3,blocks={'main','extra','fresh','v4','v5','v6','v7'};end
if nargin<4,splits=1:5;end
refit_development_v6(out,names,blocks,splits);
end
