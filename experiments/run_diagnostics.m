function run_diagnostics(out)
%RUN_DIAGNOSTICS Convergence, local correspondence and TT forward timing.
% The published iteration cap and tolerance are used. These are independent
% fixed-parameter diagnostics, not a selection step for the main comparison.
root=fileparts(fileparts(mfilename('fullpath'))); if nargin<1, out=fullfile(root,'results'); end
if ~exist(out,'dir'), mkdir(out); end
f=fopen(fullfile(out,'diagnostics.csv'),'w'); assert(f>=0);
cleanup=onCleanup(@()fclose(f)); %#ok<NASGU>
fprintf(f,['dataset,split,iterations,status,fit_s,initial,final,max_increase,relative_change,' ...
         'auc,auc_no_local,auc_shuffled,shuffle_std,local_ratio,local_spread,tt_forward_s,explicit_forward_s,rel_diff,core_count,tensor_count\n']);
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
for dataset={'birds','emotions','genbase'}
    name=dataset{1}; data=load(fullfile(root,'data',[name '.mat']),'X','Y');
    X=data.X; Y=full(double(data.Y)); n=size(X,1); l=size(Y,2);
    P=dlmread(fullfile(root,'protocol',[name '.csv']),',');
    for j=1:5
        I=P(1:round(.6*n),j); T=P(round(.8*n)+1:end,j);
        p=struct('bias',1,'text',issparse(X),'transform',1); alpha=100;
        if p.text, p.bias=.1; alpha=.25; end
        [Z,N,p]=mlpc_features(X(I,:),p); [Q,U]=mlpc_features(X(T,:),p);
        o=struct('r1',l,'r2',10,'lambda1',.1,'lambda2',.1,'max_iter',1000,...
                 'warm_lambda',alpha,'neighbor_x',N,'seed',17);
        [m,h]=mlpc_fit(Z,Y(I,:),o);
        [S,w]=mlpc_predict(m,Q,U); z=mlpc_metrics(Y(T,:),S);
        base=mlpc_metrics(Y(T,:),w.globalScores);
        rng(1000+j,'twister'); perm=zeros(20,1); shuffled=m;
        for a=1:numel(perm)
            % Reassign training-local models while keeping queries, their
            % features and neighbors unchanged. Global weights never move.
            shuffled.B(1:m.n,:)=m.B(randperm(m.n),:);
            s=mlpc_predict(shuffled,Q,U); score=mlpc_metrics(Y(T,:),s);
            perm(a)=score.auc;
        end
        ratio=norm(w.local,'fro')/max(eps,norm(S,'fro'));
        spread=norm(bsxfun(@minus,w.Bquery,mean(w.Bquery,1)),'fro')/max(eps,norm(w.Bquery,'fro'));
        [t1,t2,err]=time_forward(m,Z);
        ob=h.objective; rel=abs(ob(end)-ob(end-1))/max(eps,ob(end-1));
        fprintf(f,'%s,%d,%d,%s',name,j,h.n_iter,h.status);
        fprintf(f,',%.15g',[h.seconds ob(1) ob(end) max([0;diff(ob)]) rel z.auc base.auc mean(perm) std(perm) ...
                 ratio spread t1 t2 err numel(m.A)+numel(m.B)+numel(m.C) l*m.d*(m.n+1)]);
        fprintf(f,'\n');
        dlmwrite(fullfile(out,sprintf('curve_%s_%d.csv',name,j)),[(0:h.n_iter)' ob],'precision','%.15g');
        fprintf('%s / %d stopped at %d (%s).\n',name,j,h.n_iter,h.status);
    end
end
end

function [t1,t2,err]=time_forward(m,X)
% Compare evaluating the SAME training-set scores from the same cores.
% Reference materializes Eq. 8's full W. Never run it on high-dimensional data.
ts=zeros(8,2); r=size(m.A,2); s=size(m.B,2);
for a=1:size(ts,1)
    t=tic;
    D=bsxfun(@plus,m.B(1:end-1,:),m.B(end,:));
    compact=mlpc_contract(X*m.C,D,r)*m.A';
    ts(a,1)=toc(t);
    t=tic;
    R=reshape(m.C,m.d*r,s)*m.B';
    W=m.A*reshape(permute(reshape(R,m.d,r,m.n+1),[2 1 3]),r,[]);
    W=reshape(W,m.labels,m.d,m.n+1);
    ref=zeros(m.n,m.labels);
    for i=1:m.n
        ref(i,:)=((W(:,:,i)+W(:,:,end))*X(i,:)')';
    end
    ts(a,2)=toc(t); clear W R
end
t1=median(ts(2:end,1)); t2=median(ts(2:end,2));
err=norm(ref-compact,'fro')/max(eps,norm(ref,'fro')); assert(err<1e-10);
end
