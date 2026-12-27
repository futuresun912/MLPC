function [S,H,parts]=predict_v3(p,X)
%PREDICT_V3 Return scores, binary predictions and additive components.
% X has the same raw column order as the matrix supplied during fitting.
switch p.recipe
    case 'rank'
        [S,H,parts]=mlpc_rank_infer(p,X);
    case {'adaptive','sparse'}
        [S,H,parts]=mlpc_sparse_infer(p,X);
    otherwise
        error('MLPC:recipe','Expected a fitted V3 pipeline.');
end
end
