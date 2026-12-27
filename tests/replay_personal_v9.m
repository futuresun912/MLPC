function replay_personal_v9(out,names,block,j)
%REPLAY_PERSONAL_V9 Compare the public API to the two-stage score cache.
% Refits one joint model per dataset. No CSV summaries are consumed.
if nargin<1,out=fullfile('rerun','v9','personal');end
if nargin<2,names={'birds','emotions','genbase','medical','yeast','rcv1s2'};end
if nargin<3,block='v9';end
if nargin<4,j=1;end
root=fileparts(fileparts(mfilename('fullpath')));
for key=names
    name=key{1};z=load(fullfile(out,sprintf('%s_%s_%d_joint.mat',name,block,j)));
    d=load(fullfile(root,'data',[name '.mat']),'X','Y');
    [I,J,T]=v4_split(name,j,block,size(d.X,1));V=full(double(d.Y(J,:)));
    a=mlpc_shortlist(name);
    opt=struct('warm_lambda',a(1,2),'lambda1',a(1,3),'lambda2',a(1,4),...
        'max_iter',a(1,5),'local_scale',a(1,6),'seed',16+j);
    [p,h]=mlpc_personal_v9(d.X(I,:),d.Y(I,:),d.X(J,:),V,opt);
    n=numel(J);u=1:n;v=n+(1:numel(T));
    z.pool(z.near==0,:)=0;
    [g,S]=mlpc_gain_v9(z.U(u,:),z.L(u,:),z.pool(u,:),V);
    r=mlpc_calibrate(full(double(d.Y(I,:))),S,V);
    assert(abs(g-h.gain)<1e-10 && isequal(r,p.rule));
    [A,H]=mlpc_infer(p,d.X(T,:));
    L=z.L(v,:);M=z.pool(v,:);
    if g~=1,L=M+g*(L-M);end
    B=z.U(v,:)+L;
    assert(max(abs(A(:)-B(:)))<1e-9 && isequal(H,mlpc_decide(B,r)));
    fprintf('%s %s %d direct replay, error %.4g\n',name,block,j,max(abs(A(:)-B(:))));
    clear p z d
end
end
