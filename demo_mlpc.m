function [pipeline,metrics]=demo_mlpc()
%DEMO_MLPC Standalone example using a synthetic multi-label classification task.
setup_mlpc();
old=rng; restore=onCleanup(@()rng(old)); %#ok<NASGU>
rng(761,'twister');
X=randn(500,24);
F=X*randn(24,7)/sqrt(24)+.6*tanh(X(:,1))*(1:7)/7;
Y=double(F+.25*randn(size(F))>.45);
idx=mlpc_split(size(X,1),17);
opt=struct('r1',6,'r2',10,'lambda1',.01,'lambda2',.1,'max_iter',150);
[pipeline,h]=mlpc_train(X(idx.train,:),Y(idx.train,:),X(idx.val,:),Y(idx.val,:),opt);
[S,H,parts]=mlpc_infer(pipeline,X(idx.test,:));
metrics=mlpc_metrics(Y(idx.test,:),S,H);
fprintf('Simulated classification example, separate from the paper benchmarks.\n');
fprintf('Iterations %d (%s), objective %.4g -> %.4g, local score norm %.4g\n',...
    h.n_iter,h.status,h.objective(1),h.objective(end),norm(parts.local,'fro'));
disp(metrics);
end
