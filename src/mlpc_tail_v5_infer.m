function [S,H,parts]=mlpc_tail_v5_infer(p,X)
%MLPC_TAIL_V5_INFER Apply a frozen V5 sparse rank model to unseen rows.
[base,~,parts]=mlpc_rank_infer(p,X);
S=mlpc_tail_v5_adjust(p,X,base);
parts.offset=parts.offset+(S-base);
H=mlpc_decide(S,p.rule);
end
