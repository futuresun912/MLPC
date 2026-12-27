function run_sparse_convergence(out)
%RUN_SPARSE_CONVERGENCE Continue selected three-dataset fits up to 1000 sweeps.
% Tests the original stopping criterion separately from the predictive
% comparison. No new selection, validation calibration or test evaluation.
root=fileparts(fileparts(mfilename('fullpath')));
if nargin<1,out=fullfile(root,'results','v2');end
f=fopen(fullfile(out,'convergence.csv'),'w');assert(f>=0);
cleanup=onCleanup(@()fclose(f)); %#ok<NASGU>
fprintf(f,['dataset,split,selected_cap,prefix_max_error,iterations,status,initial,at_cap,final,' ...
    'relative_change,max_increase,fit_seconds,zero_A,zero_B,zero_C\n']);
for ds={'birds','emotions','genbase'}
    name=ds{1}; data=load(fullfile(root,'data',[name '.mat']),'X','Y');
    P=dlmread(fullfile(root,'protocol',[name '.csv']),',');
    for j=1:5
        [p,start]=refit_sparse(name,j,'sparse',out);
        I=P(1:round(.6*size(data.X,1)),j);
        [Z,N]=mlpc_features(data.X(I,:),p.features);
        % These three datasets use maps 1 and 2, no training offsets.
        assert(p.map~=3 && isempty(p.prior) && ~any(p.offset));
        o=rmfield(p.model.opt,'r1');
        cap=o.max_iter;o.max_iter=1000;o.tol=1e-4;
        [m,h]=mlpc_sparse_fit(Z,data.Y(I,:),N,o);
        obj=h.objective;last=numel(start.objective);
        prefix=norm(start.objective-obj(1:last),Inf);
        assert(prefix<1e-9*max(1,obj(1)) && all(isfinite(obj)));
        assert(all(diff(obj)<=1e-10*max(1,obj(1:end-1))));
        rel=abs(obj(end)-obj(end-1))/max(eps,obj(end-1));
        fprintf(f,'%s,%d,%d,%.15g,%d,%s',name,j,cap,prefix,h.n_iter,h.status);
        fprintf(f,',%.15g',[obj(1) obj(last) obj(end) rel max([0;diff(obj)]) h.seconds ...
            1-nnz(m.A)/numel(m.A) 1-nnz(m.B)/numel(m.B) 1-nnz(m.C)/numel(m.C)]);
        fprintf(f,'\n');
        fprintf('%s %d %s after %d sweeps.\n',name,j,h.status,h.n_iter);
    end
end
end
