function [pipeline,metrics]=demo_icdm()
%DEMO_ICDM Synthetic single-view example with separate calibration rows.
addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))),'src'));
state=rng;restore=onCleanup(@()rng(state)); %#ok<NASGU>
rng(761,'twister');
X=randn(500,24);
F=X*randn(24,7)/sqrt(24)+.6*tanh(X(:,1))*(1:7)/7;
Y=double(F+.25*randn(size(F))>.45);
idx=mlpc_split(size(X,1),17);
[pipeline,info]=mlpc_pipeline(X(idx.train,:),Y(idx.train,:),X(idx.val,:),Y(idx.val,:));
[S,H]=mlpc_infer(pipeline,X(idx.test,:));
metrics=mlpc_metrics(Y(idx.test,:),S,H);
fprintf('Synthetic MLPC example with %d fit, %d validation and %d test rows.\n',...
    info.fitRows,info.selectedOn,numel(idx.test));
fprintf('Jaccard %.4f, example AUC %.4f, macro F1 %.4f, micro F1 %.4f\n',...
    metrics.acc,metrics.auc,metrics.macro,metrics.micro);
end
