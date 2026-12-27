function [p,h,anchor]=mlpc_penalty_v11(X,Y,Q,V,arm,seed)
%MLPC_PENALTY_V11 First feasible dense-start ESTF along a fixed cost path.
% [p,h,anchor]=mlpc_penalty_v11(Xtrain,Ytrain,Xval,Yval,'p22',17)
% Fits the unmasked V10 models, starting with the matched-cost anchor.
% Choose the first fit that retains every row and meets all three exact
% zero floors. If exhausted, p equals anchor and p.feasible is false.
% With fewer than four labels a full-row A cannot meet its zero target.
% In that case only the anchor is fit.
% Q and V only calibrate each fit. Pass [] for both to obtain a training
% log h with no pipeline. In that case use h(1) if no fit is feasible.
if nargin<5,arm='p22';end
if nargin<6,seed=17;end
% Feasibility is nonmonotone. Probe both sides of the reference because
% a larger penalty can reduce sparsity in a core.
grid=[1 1.25 .8 1.125 8/9 1.5 2/3 2 .5];
if size(Y,2)<4,grid=1;end
for j=1:numel(grid)
    [q,row]=mlpc_penalty_v10(X,Y,Q,V,arm,seed,grid(j));
    h(j)=row; %#ok<AGROW>
    if ~isempty(q),q.index=j;end
    if j==1,anchor=q;end
    if row.feasible
        p=q;
        return
    end
end
p=anchor;
end
