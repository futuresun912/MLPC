function test_refit_v3(block,splits,out)
%TEST_REFIT_V3 Refit every primary model from features and validation data.
% Needs the private predictions or a rerun. Defaults to split 1.
if nargin<1,block='main';end
if nargin<2,splits=1;end
root=fileparts(fileparts(mfilename('fullpath')));
if nargin<3,out=fullfile(root,'results','v3');end
assert(any(strcmp(block,{'main','extra','fresh'}))&&all(ismember(splits,1:5)));
folder=fullfile(root,'protocol');if ~strcmp(block,'main'),folder=fullfile(folder,block);end
for key={'birds','emotions','genbase','medical','yeast','rcv1s2'}
    name=key{1};d=load(fullfile(root,'data',[name '.mat']),'X');
    P=dlmread(fullfile(folder,[name '.csv']),',');
    for j=splits
        initial=rng;
        p=fit_v3(name,j,block);T=P(round(.8*size(P,1))+1:end,j);
        [S,H,w]=predict_v3(p,d.X(T,:));
        assert(isequal(initial,rng));
        assert(norm(w.globalScores+w.local+w.offset-S,'fro')<1e-10);
        switch p.recipe
            case 'rank'
                ref=load(fullfile(out,'predictions','rank',sprintf('rank_%s_joint_%s_%d_60.mat',name,block,j)));
            case 'adaptive'
                q=load(fullfile(out,'predictions','joint',sprintf('%s_%s_%d.mat',block,name,j)));
                ref=q.pred.adaptive;
            case 'sparse'
                if strcmp(block,'fresh')
                    ref=load(fullfile(out,'predictions','rcv',sprintf('fresh_%d.mat',j)));
                else
                    v2=fullfile(fileparts(out),'v2');
                    if strcmp(block,'extra'),v2=fullfile(v2,block);end
                    ref=load(fullfile(v2,'predictions',sprintf('rcv1s2_%d_sparse.mat',j)));
                end
        end
        e=max(abs(S(:)-ref.S(:)));
        assert(e<1e-9 && isequal(H,ref.H));
        fprintf('%s %s %d max score difference %.3g.\n',block,name,j,e);
        clear p ref S H w
    end
end
end
