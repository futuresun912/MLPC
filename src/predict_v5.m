function [S,H,parts]=predict_v5(p,X)
%PREDICT_V5 Apply a frozen V5 estimator to new examples.
switch p.recipe
    case 'tail5'
        [S,H,parts]=mlpc_tail_v5_infer(p,X);
    case 'yeast5'
        [S,H,parts]=mlpc_yeast_v5_infer(p,X);
    otherwise
        [S,H,parts]=predict_v4(p,X);
end
end
