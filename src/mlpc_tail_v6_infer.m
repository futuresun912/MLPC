function [S,H,parts,raw]=mlpc_tail_v6_infer(p,X)
%MLPC_TAIL_V6_INFER Apply one calibrated score link to the frozen TT.
base=p;base.rule=[]; % Defer decisions until after the low-score correction.
[raw,~,parts]=mlpc_rank_infer(base,X);
S=mlpc_tail_v6_adjust(p,X,raw);
if strcmp(p.recipe,'lexicon6'),S=mlpc_terms_infer(p.lexicon,X,S);end
parts.offset=parts.offset+(S-raw);
H=mlpc_decide(S,p.rule);
end
