function test_refit_v4(block,splits,out,names)
%TEST_REFIT_V4 Rebuild from input matrices and compare held-out scores.
% Requires the private V4 distribution or a previous run_v4 output.
if nargin<1,block='v4';end
if nargin<2,splits=1;end
root=fileparts(fileparts(mfilename('fullpath')));
if nargin<3,out=fullfile(root,'results','v4');end
if nargin<4,names={'birds','emotions','genbase','medical','yeast','rcv1s2'};end
if ischar(names),names={names};end
for key=reshape(names,1,[])
    name=key{1};
    data=load(fullfile(root,'data',[name '.mat']),'X');
    for j=reshape(splits,1,[])
        [~,~,T]=v4_split(name,j,block,size(data.X,1));
        state=rng;p=fit_v4(name,j,block);
        f=compile_v4(p);[S,H,parts]=f(data.X(T,:));
        assert(isequal(state,rng)&&norm(S-parts.globalScores-parts.local-parts.offset,'fro')<1e-8);
        ref=load(fullfile(out,'predictions',sprintf('%s_%s_%d.mat',name,block,j)),'S','H');
        err=max(abs(S(:)-ref.S(:)));
        assert(err<1e-9&&isequal(H,ref.H));
        fprintf('%s %s %d max difference %.4g.\n',name,block,j,err);
        clear p f
    end
end
end
