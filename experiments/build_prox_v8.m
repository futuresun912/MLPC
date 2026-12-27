function folder=build_prox_v8()
%BUILD_PROX_V8 Compile optional CPU MEX for squared l1 row shrinkage.
% Requires a C++11 compiler. Use opt.fastProx=true to opt in afterwards.
root=fileparts(fileparts(mfilename('fullpath')));
folder=fullfile(root,'rerun','prox_mex');
if ~exist(folder,'dir'),mkdir(folder);end
name='mlpc_prox_v8_mex';
source=fullfile(root,'src',[name '.cpp']);
target=fullfile(folder,[name '.' mexext]);
clear mlpc_prox_v8_mex
if exist('OCTAVE_VERSION','builtin'),mex('-o',target,source);
else,mex('-O','-outdir',folder,source);end
rehash;
original=path;addpath(folder,'-begin');
try
    assert(exist(name,'file')==3&&strcmp(which(name),target),'Check the MEX search path.');
    test_prox_v8();
catch err
    path(original);
    clear mlpc_prox_v8_mex
    rethrow(err);
end
end
