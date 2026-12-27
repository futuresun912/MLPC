function test_pipeline_v11(out)
%TEST_PIPELINE_V11 End-to-end release check using real V11 records.
% Pass the directory containing predictions and development subfolders.
if nargin<1,out=fullfile('rerun','v11');end
root=fileparts(fileparts(mfilename('fullpath')));
for ds={'birds','emotions','genbase','medical','yeast','rcv1s2'}
    name=ds{1};d=load(fullfile(root,'data',[name '.mat']),'X','Y');
    [I,J,T]=v4_split(name,1,'v11',size(d.X,1));X=d.X(T,:);
    file=[name '_v11_1.mat'];
    for mode={'extended','refit'}
        if strcmp(mode{1},'refit')
            fold='development';n=numel(I)+numel(J);
        else
            fold='predictions';n=numel(I);
        end
        z=load(fullfile(out,fold,file),'S','H','rule');
        [p,info]=mlpc_pipeline(d.X(I,:),d.Y(I,:),d.X(J,:),d.Y(J,:),mode{1},name,17);
        assert(info.fitRows==n&&info.budgetMet&&isequal(p.rule,z.rule));
        [A,H]=predict_v7(p,X);
        assert(max(abs(A(:)-z.S(:)))<1e-9&&isequal(H,z.H));
        F=compile_v11(p,false);G=compile_v11(p,true);
        [B,D]=F(X);[C,E]=G(X);
        delta=max(abs(B(:)-C(:)));drift=max(abs(B(:)-A(:)));
        assert(isequal(D,E)&&delta<1e-9);
        fprintf('%s %s native %.4g fixed %.4g decisions %d\n',name,mode{1},delta,drift,nnz(D~=H));
        clear F G p
    end
end
end
