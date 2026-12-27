function folder=build_yeast_mex()
%BUILD_YEAST_MEX Opt in to native L1 distances for this MATLAB/Octave session.
% Run setup_mlpc first. Requires a configured C++ compiler, plus mkoctfile
% on Octave. No compiler is needed to run the default MATLAB implementation.
% Disable after use with rmpath(folder) and clear mlpc_yeast_l1_mex.
root=fileparts(fileparts(mfilename('fullpath')));
folder=fullfile(root,'rerun','mex');
if ~exist(folder,'dir'),mkdir(folder);end
name='mlpc_yeast_l1_mex';
source=fullfile(root,'src',[name '.cpp']);
target=fullfile(folder,[name '.' mexext]);
clear mlpc_yeast_l1_mex
if exist('OCTAVE_VERSION','builtin')
    mex('-o',target,source);
else
    mex('-O','-outdir',folder,source);
end
rehash;
if exist(target,'file')~=3
    error('MLPC:yeastBuild','Unable to locate compiled file %s.',target);
end
original=path;
addpath(folder,'-begin');
try
    assert(strcmp(which(name),target),'Another file shadows the Yeast MEX.');
    assert(isequal(mlpc_yeast_l1_mex([1 2;4 1]),[0 4;4 0]));
catch err
    path(original);
    clear mlpc_yeast_l1_mex
    rethrow(err);
end
fprintf('Enabled optional Yeast MEX in %s.\n',folder);
end
