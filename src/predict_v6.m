function [S,H,parts]=predict_v6(p,X)
%PREDICT_V6 Apply the model and the frozen decision rule.
switch p.recipe
    case {'tail6','lexicon6'}
        [S,H,parts]=mlpc_tail_v6_infer(p,X);
    case 'yeast6'
        [S,H,parts]=mlpc_yeast_v6_infer(p,X);
    otherwise
        [S,H,parts]=predict_v5(p,X);
end
end
