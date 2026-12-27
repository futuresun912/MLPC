function run_sparse_attribution(out)
%RUN_SPARSE_ATTRIBUTION Post-fit interventions on the V2 selected models.
% Test predictions never determine shrinkage. The multiplier is the
% validation least-squares coefficient, clipped to [0,1]. At zero the
% local fit is retained but its test contribution is explicitly disabled.
root=fileparts(fileparts(mfilename('fullpath')));
if nargin<1,out=fullfile(root,'results','v2');end
f=fopen(fullfile(out,'local_interventions.csv'),'wt');assert(f>=0);
cleanup=onCleanup(@()fclose(f)); %#ok<NASGU>
old=rng; restore=onCleanup(@()rng(old)); %#ok<NASGU>
fprintf(f,'dataset,split,weight,full_auc,removed_auc,shuffled_auc,shuffled_sd,shrunken_auc,full_mse,removed_mse,shrunken_mse,refit_max_abs_error\n');
for ds={'birds','emotions','genbase'}
    name=ds{1};data=load(fullfile(root,'data',[name '.mat']),'X','Y');
    P=dlmread(fullfile(root,'protocol',[name '.csv']),',');n=size(data.X,1);
    for i=1:5
        p=refit_sparse(name,i,'sparse',out);
        V=P(round(.6*n)+1:round(.8*n),i);T=P(round(.8*n)+1:end,i);
        [Sv,~,dv]=mlpc_sparse_infer(p,data.X(V,:));
        D=adjustment(dv,p);E=data.Y(V,:)-(Sv-D);
        w=min(1,max(0,sum(D(:).*E(:))/max(eps,sum(D(:).^2))));
        [S,~,dt]=mlpc_sparse_infer(p,data.X(T,:));Y=data.Y(T,:);
        tag=fullfile(out,'predictions',sprintf('%s_%d_sparse.mat',name,i));
        refit=NaN;
        if exist(tag,'file')
            ref=load(tag,'S');refit=max(abs(S(:)-ref.S(:)));
        end
        D=adjustment(dt,p);base=S-D;shrunk=base+w*D;
        a=mlpc_metrics(Y,S);b=mlpc_metrics(Y,base);c=mlpc_metrics(Y,shrunk);
        mse=@(F)mean((Y(:)-F(:)).^2);z=zeros(20,1);p2=p;
        rng(i+997,'twister');nt=p.model.n;
        for j=1:numel(z)
            p2.model.B(1:nt,:)=p.model.B(randperm(nt),:);
            u=mlpc_metrics(Y,mlpc_sparse_infer(p2,data.X(T,:)));
            z(j)=u.auc;
        end
        fprintf(f,'%s,%d',name,i);
        fprintf(f,',%.15g',[w a.auc b.auc mean(z) std(z) c.auc mse(S) mse(base) mse(shrunk) refit]);
        fprintf(f,'\n');
    end
end
end
function D=adjustment(parts,p)
D=parts.local;D(:,p.unseen)=0;
end
