function setup_mlpc()
%SETUP_MLPC Add public entry points, numerical code, experiments and tests.
root=fileparts(mfilename('fullpath'));
addpath(root,fullfile(root,'src'),fullfile(root,'multiview'),...
    fullfile(root,'experiments'),fullfile(root,'tests'));
end
