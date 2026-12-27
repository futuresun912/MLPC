function cache_personal_v9(out,names,blocks,splits)
%CACHE_PERSONAL_V9 Build compact score components for matched calibrations.
% No held-out labels are loaded into the cache. Store weighted neighbor
% dispersion and the mean local map instead of the large feature core.
if nargin<2,names={'birds','emotions','genbase','medical','yeast','rcv1s2'};end
if nargin<3,blocks={'v8','v9'};end
if nargin<4,splits=1:5;end
if ~exist(out,'dir'),mkdir(out);end
root=fileparts(fileparts(mfilename('fullpath')));
for block=blocks
    b=block{1};
    for key=names
        name=key{1};d=load(fullfile(root,'data',[name '.mat']),'X','Y');
        plan=mlpc_shortlist(name);a=plan(1,:);
        for j=splits
            [I,J,T]=v4_split(name,j,b,size(d.X,1));
            for mode={'joint','global','local'}
                arm=mode{1};
                file=fullfile(out,sprintf('%s_%s_%d_%s.mat',name,b,j,arm));
                if exist(file,'file'),continue;end
                opt=struct('r2',10,'warm_lambda',a(2),'lambda1',a(3),'lambda2',a(4),...
                    'max_iter',a(5),'local_scale',a(6),'seed',16+j,'mode',arm,'transfer',.35);
                [p,h]=mlpc_personal_v8(d.X(I,:),d.Y(I,:),d.X(J,:),d.Y(J,:),opt);
                m=p.model;
                assert(all(isfinite(h.objective)) && all(diff(h.objective)<=1e-10*max(1,h.objective(1:end-1))));
                within=1-cellfun(@(x)nnz(x)/max(1,nnz(any(x,2))*size(x,2)),{m.A,m.B,m.C});
                assert(all(within>=[.75 2/3 .75]-1e-12));
                [Z,N]=mlpc_features(d.X([J;T],:),p.features);
                [S,q,pool]=mlpc_predict(m,Z,N,5);
                U=q.globalScores;L=q.local;B=q.Bquery;bc=mean(m.B(1:end-1,:),1);
                if strcmp(arm,'global')
                    G=zeros(size(B,2));spread=zeros(size(B,1),1);
                    assert(~any(L(:)));
                else
                    G=m.weberCache.gram;
                    w=bsxfun(@rdivide,q.similarity,max(eps,sum(q.similarity,2)));
                    spread=zeros(size(B,1),1);
                    for t=1:size(w,2)
                        E=m.B(q.indices(:,t),:)-B;
                        spread=spread+w(:,t).*max(0,sum((E*G).*E,2));
                    end
                end
                assert(isequal(S,U+L));
                near=q.similarity(:,1);b0=m.B(end,:);old=p.rule;
                save([file '.tmp'],'U','L','B','pool','near','spread','b0','bc','G','h','within','old','-v7');
                movefile([file '.tmp'],file,'f');
                fprintf('%s %s %d %s %.3f\n',name,b,j,arm,h.seconds);
                clear p m q U L S B Z N
            end
        end
    end
end
end
