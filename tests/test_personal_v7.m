function test_personal_v7(name,split,out)
%TEST_PERSONAL_V7 Check explicit coefficient maps, matched controls and isolation.
% test_personal_v7() checks small dense and sparse examples without data.
% test_personal_v7('birds',1) refits three modes and compares 25 records
% to results/v7/personal_birds.csv. Requires the prepared input matrices.
if nargin>0
    if nargin<2,split=1;end
    if nargin<3,out=fullfile(fileparts(fileparts(mfilename('fullpath'))),'results','v7');end
    assert(isscalar(split)&&ismember(split,1:5));
    verify_rows(name,split,out);
    return
end
state=rng;restore=onCleanup(@()rng(state)); %#ok<NASGU>
rng(7221,'twister');
X=randn(38,16);Y=double(rand(38,7)<.36);
Q=randn(10,16);V=double(rand(10,7)<.34);T=randn(11,16);
for sparseInput=[false true]
    if sparseInput
        X=sparse(X>1);Q=sparse(Q>1);T=sparse(T>1);T(1,:)=0;
    end
    f=struct('bias',1,'text',sparseInput,'transform',1);
    if sparseInput,f.bias=.1;end
    [Z,N,f]=mlpc_features(X,f);[P,NP]=mlpc_features(T,f);
    for mode={'joint','global','local'}
        o=struct('r2',10,'seed',34,'max_iter',5,'mode',mode{1});
        prior=rng;
        [a,h]=personal_fit_v7(X,Y,Q,V,T,o);
        b=personal_fit_v7(X,Y,Q,1-V,T,o);
        assert(isequal(prior,rng) && isequal(a.score,b.score));
        assert(isequal(a.decision,mlpc_decide(a.score,a.rule)));
        assert(all(diff(h.objective)<=1e-10));
        % Reconstruct each effective D-by-L map without the Gram shortcut.
        m=mlpc_sparse_fit(Z,Y,N,o);m.fixedWeber=true;
        [~,parts]=mlpc_predict(m,P,NP,5);
        r=size(Y,2);s=o.r2;d=size(Z,2);n=size(T,1);
        U=zeros(d*r,s);
        for i=1:s
            D=m.C(:,(i-1)*r+(1:r))*m.A';U(:,i)=D(:);
        end
        individual=U*parts.Bquery';
        common=U*m.B(end,:)';
        maps=individual+common;
        expected=norm(maps-mean(maps,2),'fro')/max(eps,norm(maps,'fro'));
        assert(abs(a.variation-expected)<1e-10);
        assert(norm(a.score-apply_maps(maps,P,r),'fro')<1e-10);
        if strcmp(mode{1},'joint')
            pooled=common+U*mean(m.B(1:end-1,:),1)';
            assert(norm(a.pool-apply_maps(repmat(pooled,1,n),P,r),'fro')<1e-10);
            assert(norm(a.drop-P*reshape(common,d,r),'fro')<1e-10);
            assert(isequal(a.random,b.random)&&size(a.random,3)==20);
            rng(130000+o.seed,'twister');
            for j=1:20
                check=apply_maps(maps(:,randperm(n)),P,r);
                assert(norm(a.random(:,:,j)-check,'fro')<1e-10);
            end
        elseif strcmp(mode{1},'global')
            assert(a.variation==0 && a.local_ratio==0);
        else
            assert(~any(common));
        end
    end
end
disp('PASS V7 matched controls, coefficient variation, permutation scores and validation isolation.');
end

function S=apply_maps(maps,P,r)
S=zeros(size(P,1),r);
for i=1:size(P,1)
    S(i,:)=P(i,:)*reshape(maps(:,i),size(P,2),r);
end
end

function verify_rows(name,split,out)
tmp=tempname;mkdir(tmp);cleanup=onCleanup(@()rmdir(tmp,'s')); %#ok<NASGU>
before=rng;
run_personal_v7(tmp,name,split,'v7');
assert(isequal(before,rng));
file=['personal_' name '.csv'];
[ids1,a]=read_rows(fullfile(out,file),split);[ids2,b]=read_rows(fullfile(tmp,file),split);
assert(isequal(ids1,ids2)&&size(a,1)==25&&isequal(size(a),size(b)));
assert(all(abs(a(:)-b(:))<1e-8*max(1,abs(a(:)))));
fprintf('PASS %s split %d, 25 personalization records.\n',name,split);
end

function [ids,x]=read_rows(path,split)
lines=regexp(strtrim(fileread(path)),'\r?\n','split');
width=numel(strsplit(lines{1},','))-5;
x=zeros(0,width);ids=cell(0,5);
for k=2:numel(lines)
    columns=strsplit(lines{k},',');
    if str2double(columns{3})~=split,continue;end
    ids(end+1,:)=columns(1:5); %#ok<AGROW>
    x(end+1,:)=str2double(columns(6:end)); %#ok<AGROW>
end
end
