function test_refit_v6(block,splits,out,names)
%TEST_REFIT_V6 Rebuild from input matrices and compare held-out scores.
% Requires the private V6 distribution or a previous run_v6 output.
if nargin<1,block='v6';end
if nargin<2,splits=1;end
root=fileparts(fileparts(mfilename('fullpath')));
if nargin<3,out=fullfile(root,'results','v6');end
if nargin<4,names={'birds','emotions','genbase','medical','yeast','rcv1s2'};end
if ischar(names),names={names};end
for key=reshape(names,1,[])
    name=key{1};
    data=load(fullfile(root,'data',[name '.mat']),'X');
    for j=reshape(splits,1,[])
        [~,~,T]=v4_split(name,j,block,size(data.X,1));
        state=rng;[p,h]=fit_v6(name,j,block);
        f=compile_v6(p);[S,H,parts]=f(data.X(T,:));
        assert(isequal(state,rng)&&norm(S-parts.globalScores-parts.local-parts.offset,'fro')<1e-8);
        ref=load(fullfile(out,'predictions',sprintf('%s_%s_%d.mat',name,block,j)),'S','H');
        err=max(abs(S(:)-ref.S(:)));
        assert(err<1e-9&&isequal(H,ref.H));
        fprintf('%s %s %d max difference %.4g.\n',name,block,j,err);
        if strcmp(name,'medical')
            d=load(fullfile(root,'data','medical.mat'),'Y');
            [I,J]=v4_split(name,j,block,size(data.X,1));
            aug=mlpc_lexicon_v6(p,h,data.X(I,:),d.Y(I,:),data.X(J,:),d.Y(J,:));
            ref=load(fullfile(out,'predictions',sprintf('%s_%s_%d.mat',name,block,j)),'extra');
            [a,b]=predict_v6(aug,data.X(T,:));
            assert(max(abs(a(:)-ref.extra.lexicon.S(:)))<1e-9&&isequal(b,ref.extra.lexicon.H));
        end
        clear p f
    end
end
end
