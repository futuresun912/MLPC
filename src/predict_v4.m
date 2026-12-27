function [S,H,parts]=predict_v4(p,X)
%PREDICT_V4 Query frozen models. Columns must match training features.
switch p.recipe
    case 'local4'
        [S,H,parts]=mlpc_local_v4_infer(p,X);
    case 'tail4'
        [S,H,parts]=mlpc_tail_v4_infer(p,X);
    case 'yeast4'
        [S,H,parts]=mlpc_yeast_v4_infer(p,X);
    case {'rank','sparse'}
        [S,H,parts]=predict_v3(p,X);
    otherwise
        error('MLPC:recipe','Use a model returned by mlpc_train_v4 or fit_v4.');
end
end
