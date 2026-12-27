function [p,h]=mlpc_lexicon_v6(p,h,X,Y,Q,V)
%MLPC_LEXICON_V6 Optional additional supervision for MULAN Medical only.
% Call with the tail6 fit, its history and the same ordered train/val rows.
% The fixed V2 token groups and V3 alignment add information beyond X,Y.
% Do not compare this arm to feature-only competitors as a matched protocol.
assert(strcmp(p.recipe,'tail6') && size(X,1)==p.model.n && ...
    isequal(p.count,full(sum(Y,1))) && isequal(size(h.scores),size(V)));
p.lexicon=mlpc_align_prior(X,Y);p.recipe='lexicon6';
h.scores=mlpc_terms_infer(p.lexicon,Q,h.scores);
[p.rule,~,m]=mlpc_calibrate(Y,h.scores,V);
a=m.auc_label;if ~isfinite(a),a=m.auc;end
p.quality=(m.acc+m.auc+m.macro+m.micro+2*a)/6;
h.validation=m;
end
