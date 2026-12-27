function time_prox_v8(file,names)
%TIME_PROX_V8 CPU time of full sparse transfer fits with and without MEX.
% One warm-up per backend. Three timed pairs alternating which runs first.
% Excludes preprocessing, compilation, calibration and query prediction.
if nargin<1,file=fullfile('rerun','v8','train_speed.csv');end
if nargin<2,names={'birds','emotions','genbase','medical','yeast','rcv1s2'};end
assert(exist('mlpc_prox_v8_mex','file')==3,'Run build_prox_v8 first.');
root=fileparts(fileparts(mfilename('fullpath')));
folder=fileparts(file);if ~isempty(folder)&&~exist(folder,'dir'),mkdir(folder);end
f=fopen(file,'w');assert(f>=0);closer=onCleanup(@()fclose(f)); %#ok<NASGU>
fprintf(f,'dataset,block,split,rep,first_native,matlab_cpu_s,mex_cpu_s,speedup,max_score_gap,decision_changes,max_objective_gap,support_changes\n');
for k=reshape(names,1,[])
    name=k{1};
    d=load(fullfile(root,'data',[name '.mat']),'X','Y');
    [I,J,T]=v4_split(name,1,'v8',size(d.Y,1));
    cfg=struct('bias',1,'text',issparse(d.X),'transform',1);
    if cfg.text,cfg.bias=.1;end
    [Z,N,cfg]=mlpc_features(d.X(I,:),cfg);[Q,U]=mlpc_features(d.X(J,:),cfg);
    [R,L]=mlpc_features(d.X(T,:),cfg);Y=d.Y(I,:);V=d.Y(J,:);
    plan=mlpc_shortlist(name);a=plan(1,:);
    o=struct('r2',10,'seed',17,'mode','joint','transfer',.35,'warm_lambda',a(2),...
        'lambda1',a(3),'lambda2',a(4),'max_iter',a(5),'local_scale',a(6));
    pred=cell(1,2);dec=pred;obj=pred;support=pred;
    for rep=0:3
        order=[1 2];if mod(rep,2),order=[2 1];end
        elapsed=zeros(1,2);
        for arm=order
            o.fastProx=arm==2;
            t=cputime;
            [m,h]=mlpc_sparse_fit(Z,Y,N,o);
            elapsed(arm)=cputime-t;
            m.fixedWeber=true;[centers,G]=mlpc_weber_geometry(m);
            m.weberCache=struct('centers',centers,'gram',G);
            rule=mlpc_calibrate(Y,mlpc_predict(m,Q,U),V);
            pred{arm}=mlpc_predict(m,R,L);
            dec{arm}=mlpc_decide(pred{arm},rule);
            obj{arm}=h.objective;
            support{arm}={find(m.A),find(m.B),find(m.C)};
            clear m
        end
        gap=max(abs(pred{1}(:)-pred{2}(:))); flips=nnz(dec{1}~=dec{2});
        delta=max(abs(obj{1}-obj{2})); changes=0;
        for c=1:3
            if ~isequal(support{1}{c},support{2}{c})
                changes=changes+numel(setxor(support{1}{c},support{2}{c}));
            end
        end
        assert(gap<1e-8 && flips==0 && changes==0 && delta<1e-8*max(1,obj{1}(1)));
        if rep>0
            fprintf(f,'%s,v8,1,%d,%d,%.10g,%.10g,%.10g,%.10g,%d,%.10g,%d\n',...
                name,rep,order(1)==2,elapsed(1),elapsed(2),elapsed(1)/elapsed(2),gap,flips,delta,changes);
            fprintf('%s pair %d, %.3fx CPU, score gap %.3g.\n',name,rep,elapsed(1)/elapsed(2),gap);
        end
    end
end
end
