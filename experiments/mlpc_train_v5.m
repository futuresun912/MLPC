function [p,h,previous]=mlpc_train_v5(name,X,Y,Q,V,seed)
%MLPC_TRAIN_V5 Train on X,Y. Use only Q,V for selection and calibration.
% The optional third output reuses the Medical TT for a matched V4 control.
if nargin<6,seed=17;end
previous=[];
switch name
    case 'medical'
        [p,h,previous]=mlpc_tail_v5(X,Y,Q,V,seed);
    case 'yeast'
        [p,h]=mlpc_yeast_v5(X,Y,Q,V,seed);p.recipe='yeast5';
    case {'birds','emotions','genbase','rcv1s2'}
        [p,h]=mlpc_train_v4(name,X,Y,Q,V,seed);
    otherwise
        error('MLPC:dataset','Unknown V5 configuration.');
end
end
