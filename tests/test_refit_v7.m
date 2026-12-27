function test_refit_v7(block,splits,out,names)
%TEST_REFIT_V7 Recompute from raw matrices and verify archived V7 scores.
if nargin<1,block='v7';end
if nargin<2,splits=1;end
root=fileparts(fileparts(mfilename('fullpath')));
if nargin<3,out=fullfile(root,'results','v7');end
if nargin<4,names={'birds','emotions','genbase','medical','yeast','rcv1s2'};end
if ischar(names),names={names};end
for key=reshape(names,1,[])
    name=key{1};
    data=load(fullfile(root,'data',[name '.mat']),'X');
    for j=reshape(splits,1,[])
        [~,~,T]=v4_split(name,j,block,size(data.X,1));
        state=rng;[p,h]=fit_v7(name,j,block);
        f=compile_v7(p);[S,H,parts]=f(data.X(T,:));
        assert(isequal(state,rng)&&norm(S-parts.globalScores-parts.local-parts.offset,'fro')<1e-8);
        ref=load(fullfile(out,'predictions',sprintf('%s_%s_%d.mat',name,block,j)),'S','H','extra');
        err=max(abs(S(:)-ref.S(:)));
        assert(err<1e-9&&isequal(H,ref.H));
        if strcmp(name,'medical')
            [~,~,~,before]=f(data.X(T,:));
            assert(max(abs(before(:)-ref.extra.previous(:)))<1e-9);
            assert(max(abs(h.scores(:)-ref.extra.validation(:)))<1e-9);
        end
        fprintf('%s %s %d max difference %.4g.\n',name,block,j,err);
        clear p f
    end
end
end
