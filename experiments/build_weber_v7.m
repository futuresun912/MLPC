function folder=build_weber_v7()
%BUILD_WEBER_V7 Build optional CPU Weber MEX with a configured C++ compiler.
% Requires C++11 or later and mex (mkoctfile on Octave). Avoid fast-math.
% Run setup_mlpc first. Compilation alone does not enable accelerated inference.
% Set p.model.fastWeber=true before compile_v7(p) or predict_v7(p,X).
% For the low-level mlpc_predict(m,X), set m.fastWeber=true. Set it false
% and rebuild any compiled prediction handle to disable the native loop.
root=fileparts(fileparts(mfilename('fullpath')));
folder=fullfile(root,'rerun','weber_mex');
if ~exist(folder,'dir'),mkdir(folder);end
name='mlpc_weber_v7_mex';
source=fullfile(root,'src',[name '.cpp']);
target=fullfile(folder,[name '.' mexext]);
clear mlpc_weber_v7_mex
if exist('OCTAVE_VERSION','builtin')
    mex('-o',target,source);
else
    mex('-O','-outdir',folder,source);
end
rehash;
if exist(target,'file')~=3
    error('MLPC:weberBuild','Unable to locate compiled file %s.',target);
end
original=path;
addpath(folder,'-begin');
try
    assert(strcmp(which(name),target),'Another file shadows the Weber MEX.');
    test_weber_v7();
catch err
    path(original);
    clear mlpc_weber_v7_mex
    rethrow(err);
end
fprintf('Weber MEX available in %s. Opt in with p.model.fastWeber=true.\n',folder);
end
