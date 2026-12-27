function [S,H,parts,previous]=predict_v7(p,X)
%PREDICT_V7 Single score matrix and frozen decisions for all metrics.
% For Medical, the fourth output is the corresponding V6 score matrix.
if ~strcmp(p.recipe,'tail7')
    [S,H,parts]=predict_v6(p,X);previous=S;
    return
end
base=p;base.rule=[];
[raw,~,parts]=mlpc_rank_infer(base,X);
previous=mlpc_tail_v6_adjust(p,X,raw);
S=mlpc_tail_v7_adjust(p,X,raw,previous);
parts.offset=parts.offset+(S-raw);
H=mlpc_decide(S,p.rule);
end
