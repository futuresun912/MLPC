function a=mv_path_features(D,Z)
%MV_PATH_FEATURES Build PRESS coordinates once per split, before fitting cores.
% The leave-one-out shift applies only to the training rows. Validation
% uses the same frozen response projection and anchors as future queries.
[a.K,a.response]=mv_response_features(features(D.X),D.warm,true,D.warm.pressShift);
if nargin>1,a.validation=mv_response_features(features(Z),a.response);end
end

function X=features(Z)
views=cellfun(@(z)z(:,1:end-1),Z,'UniformOutput',false);
X=horzcat(views{:});
end
