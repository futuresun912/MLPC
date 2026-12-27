function test_linear_v9(out,blocks,splits)
%TEST_LINEAR_V9 Verify separation of fit, validation calibration and inference.
%   test_linear_v9('rerun/v9') also refits all saved linear runs.
%   test_linear_v9('rerun/v9',{'v9'},1) refits one split per dataset.
saved=rng;restore=onCleanup(@()rng(saved)); %#ok<NASGU>
rng(903,'twister');
for d=[9 70 10001]
    if d==9
        X=randn(32,d);Q=randn(13,d);
    else
        X=sparse(rand(32,d)<.12);Q=sparse(rand(13,d)<.12);
    end
    Y=double(rand(32,7)<.25); V=double(rand(13,7)<.25);
    state=rng;
    [p,h,log]=mlpc_linear_v9(X,Y,Q,V,19);
    [q,u,other]=mlpc_linear_v9(X,Y,Q(end:-1:1,:),1-V,19);
    assert(isequal(rng,state)&&isequal(log,other)&&isequal(p.model,q.model));
    assert(isequal(p.features,q.features)&&isequal(h.objective,u.objective));
    [~,idx]=min(log(:,7));
    assert(idx==p.index&&all(diff(h.objective)<=1e-9));
    assert(p.features.transform==1&&numel(p.features.keep)<=1536);
    if d>10000
        assoc=bsxfun(@rdivide,full(double(X)'*Y),sqrt(1+sum(Y,1)));
        [~,ix]=sort(max(assoc,[],2),'descend');
        assert(isequal(p.features.keep,sort(ix(1:1536))));
        assert(size(p.model.neighbors,2)==d);
    end
    [Z,N]=mlpc_features(X,p.features);
    opt=p.model.opt;opt.neighbor_x=N;
    [ref,hist]=mlpc_fit(Z,Y,opt);
    % The returned cores are exactly those of the unrestricted solver.
    for k={'A','B','C'}
        assert(isequal(p.model.(k{1}),ref.(k{1})));
    end
    assert(isequal(hist.objective,h.objective));
    [S,H,parts]=mlpc_infer(p,Q);
    assert(isequal(S,parts.globalScores+parts.local)&&isequal(H,mlpc_decide(S,p.rule)));
    [rule,value]=mlpc_calibrate(Y,S,V);
    assert(isequal(rule,p.rule)&&abs(value-p.validation_score)<1e-12);
end
disp('PASS V9 linear fit isolation, original cores, training screen and calibration.');
if nargin<1,return;end
if nargin<2,blocks={'v9','v8'};end
if nargin<3,splits=1:5;end
root=fileparts(fileparts(mfilename('fullpath')));
for name={'birds','emotions','genbase','medical','yeast','rcv1s2'}
    d=load(fullfile(root,'data',[name{1} '.mat']),'X','Y');
    for block=reshape(blocks,1,[])
        for j=reshape(splits,1,[])
            tag=sprintf('%s_%s_%d.mat',name{1},block{1},j);
            z=load(fullfile(out,'linear',tag));
            [I,J,T]=v4_split(name{1},j,block{1},size(d.X,1));
            [p,h,log]=mlpc_linear_v9(d.X(I,:),d.Y(I,:),d.X(J,:),d.Y(J,:),16+j);
            assert(isequal(log,z.search)&&isequal(p.index,z.index));
            assert(abs(p.validation_score-z.quality)<1e-10);
            assert(max(abs(h.objective-z.objective))<1e-9*max(1,z.objective(1)));
            assert(isequal(p.features.keep,z.keep));
            cores={p.model.A,p.model.B,p.model.C};
            for i=1:3,assert(isequal(sum(cores{i}~=0,2),z.occ{i}));end
            [S,H]=mlpc_infer(p,d.X(T,:));
            assert(max(abs(S(:)-z.S(:)))<1e-9&&isequal(H,z.H));
            fprintf('PASS linear refit %s\n',tag);
        end
    end
end
end
