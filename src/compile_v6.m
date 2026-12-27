function infer=compile_v6(p,fixedWeber)
%COMPILE_V6 Cache Weber geometry and pack large sparse tensor contractions.
% Compile again after editing the model. The snapshot owns its cache.
% Pass true for streaming to use exactly 64 Weber updates per query,
% independent of the stopping time of other rows in a batch.
if nargin<2,fixedWeber=false;end
p=mlpc_snapshot(p,fixedWeber);
if ismember(p.recipe,{'tail6','lexicon6','rank'}) && ~p.features.cut
    % Sparse text queries touch few feature rows. Store each row contiguously
    % as a column and evaluate C' * X' without materializing a query vocabulary.
    p.model.contraction.transposed=p.model.C';
    p.model.C=[];
end
infer=@(X)predict_v6(p,X);
end
