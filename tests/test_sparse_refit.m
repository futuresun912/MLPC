function test_sparse_refit(folder,protocol)
%TEST_SPARSE_REFIT Same-environment regression against private V2 predictions.
% Refit each selected sparse model from raw features, then check every
% prediction and the per-row counts of the three freshly learned cores.
root=fileparts(fileparts(mfilename('fullpath')));
if nargin<1,folder=fullfile(root,'results','v2');end
if nargin<2,protocol=fullfile(root,'protocol');end
for ds={'birds','emotions','genbase','medical','yeast','rcv1s2'}
    name=ds{1};data=load(fullfile(root,'data',[name '.mat']),'X');
    P=dlmread(fullfile(protocol,[name '.csv']),',');
    for split=1:5
        before=rng;
        [p,h]=refit_sparse(name,split,'sparse',folder,protocol);
        T=P(round(.8*size(data.X,1))+1:end,split);
        [S,H]=mlpc_sparse_infer(p,data.X(T,:));
        assert(isequal(before,rng),'Fit changed caller random state.');
        z=load(fullfile(folder,'predictions',sprintf('%s_%d_sparse.mat',name,split)));
        err=max(abs(S(:)-z.S(:)));assert(err<1e-9&&isequal(H,z.H));
        for k={'A','B','C'}
            occ=full(sum(p.model.(k{1})~=0,2));
            assert(isequal(occ,z.(['occupied_' k{1}])));
        end
        assert(norm(h.objective-z.objective,Inf)<=1e-9*max(1,max(z.objective)));
        fprintf('%s %d max error %.3g. Decisions and core support counts agree.\n',name,split,err);
        clear p h z
    end
end
end
