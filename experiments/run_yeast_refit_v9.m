function run_yeast_refit_v9(out,reuseStrict)
%RUN_YEAST_REFIT_V9 Compare 60% and 80% Yeast fits on the same test rows.
% Refit the V7 recipe on training plus validation with the original rule.
% Run separately from Table III. Pass true only if all ten run_v7 records
% are already present under out/predictions.
if nargin<1,out=fullfile('rerun','v9','yeast');end
if nargin<2,reuseStrict=false;end
blocks={'v8','v9'};
if ~reuseStrict
    run_v7(out,'yeast',blocks);
end
refit_development_v7(out,'yeast',blocks);
end
