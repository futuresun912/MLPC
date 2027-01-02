function root=setup_mvmlpc()
%SETUP_MVMLPC Load the multi-view solver and the shared MLPC routines.
root=fileparts(mfilename('fullpath'));
addpath(fullfile(fileparts(root),'src'),fullfile(root,'src'));
end
