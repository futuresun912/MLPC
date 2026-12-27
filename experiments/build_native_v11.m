function folder=build_native_v11()
%BUILD_NATIVE_V11 Optional CPU kernels. Rebuild once per MATLAB/Octave ABI.
% The portable estimator remains available with compile_v11(p,false).
root=fileparts(fileparts(mfilename('fullpath')));
folder=fullfile(root,'rerun','native_v11');
if ~exist(folder,'dir'),mkdir(folder);end
original=path;
try
    clear mlpc_sparse_v11_mex mlpc_weber_v7_mex mlpc_counts_v11_mex
    addpath(folder,'-begin');
    for item={'mlpc_sparse_v11_mex','mlpc_weber_v7_mex','mlpc_counts_v11_mex'}
        name=item{1};file=fullfile(root,'src',[name '.cpp']);
        target=fullfile(folder,[name '.' mexext]);
        if exist('OCTAVE_VERSION','builtin')
            mex('-o',target,file);
        elseif ispc
            mex('-O','COMPFLAGS=$COMPFLAGS /fp:strict','-outdir',folder,file);
        else
            mex('-O','CXXFLAGS=$CXXFLAGS -ffp-contract=off','-outdir',folder,file);
        end
        rehash;
        assert(strcmp(which(name),target),'Another file shadows the native kernel.');
    end
    test_weber_v7
    test_sparse_v11
    test_calibration_v11
catch err
    path(original);
    clear mlpc_sparse_v11_mex mlpc_weber_v7_mex mlpc_counts_v11_mex
    rethrow(err);
end
end
