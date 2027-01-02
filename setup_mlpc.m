function setup_mlpc()
%SETUP_MLPC Load both methods and keep the previous benchmark entry points.
root=fileparts(mfilename('fullpath'));
addpath(root,fullfile(root,'MLPC'),fullfile(root,'MVMLPC'),...
    fullfile(root,'src'),fullfile(root,'MVMLPC','src'),...
    fullfile(root,'multiview'),fullfile(root,'experiments'),fullfile(root,'tests'));
end
