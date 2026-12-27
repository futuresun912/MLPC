function infer=compile_v4(p)
%COMPILE_V4 Freeze a fitted V4 predictor for repeated small-batch requests.
% infer=compile_v4(p); [S,H,parts]=infer(Xnew);
% The closure owns its snapshot. Compile again after changing the model.
% Gain depends on the relative cost of the feature map and Weber geometry.
m=p.model;
if ~strcmp(m.opt.mode,'global')&&any(any(m.B(1:end-1,:)))
    [centers,gram]=mlpc_weber_geometry(m);
    p.model.weberCache=struct('centers',centers,'gram',gram);
end
infer=@(X)predict_v4(p,X);
end
