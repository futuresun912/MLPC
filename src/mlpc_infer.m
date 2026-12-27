function [scores,labels,parts]=mlpc_infer(pipeline,X)
%MLPC_INFER Apply a frozen pipeline to new rows in the original feature space.
if size(X,2)~=pipeline.width, error('MLPC:shape','Incorrect feature width.'); end
[Z,N]=mlpc_features(X,pipeline.features);
if nargout>2
    [scores,parts]=mlpc_predict(pipeline.model,Z,N);
else
    scores=mlpc_predict(pipeline.model,Z,N);
end
if nargout>1, labels=mlpc_decide(scores,pipeline.rule); end
end
