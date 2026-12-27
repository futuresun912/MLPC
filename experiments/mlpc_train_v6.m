function [p,h,previous]=mlpc_train_v6(name,X,Y,Q,V,seed)
%MLPC_TRAIN_V6 Training on X,Y and calibration on Q,V without test rows.
% Requesting the V5 control reuses the very same fitted TT and features.
if nargin<6,seed=17;end
previous=[];
switch name
    case 'medical'
        fit=@mlpc_tail_v6;
    case 'yeast'
        fit=@mlpc_yeast_v6;
    case 'medical_lexicon'
        [p,h]=mlpc_tail_v6(X,Y,Q,V,seed);
        [p,h]=mlpc_lexicon_v6(p,h,X,Y,Q,V);
        return
    otherwise
        [p,h]=mlpc_train_v5(name,X,Y,Q,V,seed);
        return
end
if nargout>2
    [p,h,previous]=fit(X,Y,Q,V,seed);
else
    [p,h]=fit(X,Y,Q,V,seed);
end
end
