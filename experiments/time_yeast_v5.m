function time_yeast_v5(out)
%TIME_YEAST_V5 Compare optional MEX and pure MATLAB on two train/val splits.
% Run setup_mlpc and build_yeast_mex first. Use one BLAS thread for timing.
% Fit includes the validation pass and decision calibration. Inference times
% a second pass over validation features with the frozen model. No test rows.
root=fileparts(fileparts(mfilename('fullpath')));
if nargin<1,out=fullfile(root,'rerun','v5');end
folder=fullfile(root,'rerun','mex');
target=fullfile(folder,['mlpc_yeast_l1_mex.' mexext]);
if exist(target,'file')~=3
    error('MLPC:yeastBuild','Run build_yeast_mex before this optional benchmark.');
end
original=path;
restore=onCleanup(@()restore_path(original)); %#ok<NASGU>
if any(strcmp(strsplit(original,pathsep),folder)),rmpath(folder);end
base=path;
d=load(fullfile(root,'data','yeast.mat'),'X','Y');
P=dlmread(fullfile(root,'protocol','yeast.csv'),',');
n=round(.6*size(P,1));v=round(.8*size(P,1))-n;
% Warm both implementations, then alternate the order on full splits.
for k=1:2
    select_path(base,folder,target,k);
    I=P(1:min(256,n),1);J=P(n+(1:min(64,v)),1);
    p=mlpc_yeast_v5(d.X(I,:),d.Y(I,:),d.X(J,:),d.Y(J,:),17);
    mlpc_yeast_v5_infer(p,d.X(J,:));
end
rows=zeros(2,14);
for j=1:2
    I=P(1:n,j);J=P(n+(1:v),j);
    X=d.X(I,:);Y=d.Y(I,:);Q=d.X(J,:);V=d.Y(J,:);
    model=cell(1,2);histories=model;S=model;H=model;parts=model;
    fit=zeros(1,2);query=fit;
    order=1:2;if j==2,order=2:-1:1;end
    for k=order
        select_path(base,folder,target,k);
        start=cputime;
        [model{k},histories{k}]=mlpc_yeast_v5(X,Y,Q,V,16+j);
        fit(k)=cputime-start;
        start=cputime;
        [S{k},H{k},parts{k}]=mlpc_yeast_v5_infer(model{k},Q);
        query(k)=cputime-start;
    end
    same=[isequal(model{1},model{2}),...
        isequal(histories{1}.objective,histories{2}.objective),...
        isequal(S{1},S{2}),isequal(H{1},H{2}),isequal(parts{1},parts{2})];
    assert(all(same) && all(fit>0) && all(query>0));
    rows(j,:)=[j n v fit fit(1)/fit(2) query query(1)/query(2) same];
    fprintf('Yeast split %d fit %.3fx, validation inference %.3fx, exact agreement.\n',...
        j,fit(1)/fit(2),query(1)/query(2));
end
if ~exist(out,'dir'),mkdir(out);end
file=fopen(fullfile(out,'yeast_speed.csv'),'w');assert(file>=0);
closeFile=onCleanup(@()fclose(file)); %#ok<NASGU>
fprintf(file,['block,split,train_rows,validation_rows,fit_cpu_s,mex_fit_cpu_s,' ...
    'fit_ratio,infer_cpu_s,mex_infer_cpu_s,infer_ratio,identical_model,' ...
    'identical_objective,identical_scores,identical_decisions,identical_parts\n']);
fprintf(file,'main,%d,%d,%d,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%d,%d,%d,%d,%d\n',rows');
end

function select_path(base,folder,target,k)
restore_path(base);
if k==2
    addpath(folder,'-begin');
    assert(exist('mlpc_yeast_l1_mex','file')==3 && ...
        strcmp(which('mlpc_yeast_l1_mex'),target));
    assert(isequal(mlpc_yeast_l1_mex([1;3]),[0 2;2 0]));
else
    assert(~strcmp(which('mlpc_yeast_l1_mex'),target));
end
end

function restore_path(value)
clear mlpc_yeast_l1_mex
path(value);
end
