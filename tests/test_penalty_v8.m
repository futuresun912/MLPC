function test_penalty_v8(out)
%TEST_PENALTY_V8 Verify solver invariants. Optionally replay saved metrics.
% With a full run folder, also check all 150 test sets and 600 trajectories.
saved=rng;restore=onCleanup(@()rng(saved)); %#ok<NASGU>
rng(433,'twister');
for sparseCase=[false true]
    if sparseCase
        X=sparse(rand(25,65)<.2);Q=sparse(rand(8,65)<.2);
    else
        X=randn(25,7);Q=randn(8,7);
    end
    Y=double(rand(25,5)<.3);V=double(rand(8,5)<.3);
    [~,ref]=mlpc_train(X,Y,Q,V,struct('seed',103,'max_iter',1,'lambda1',0,'lambda2',0));
    state=rng;
    for arm={[2 2],[2 1],[1 2],[1 1],'ridge'}
        [p,h]=mlpc_penalty_v8(X,Y,Q,V,arm{1},103,[.02 .4],4);
        [~,idx]=max([h.quality]);
        assert(idx==p.index&&h(idx).quality==p.validation_score&&isequal(state,rng));
        for i=1:numel(h)
            assert(abs(h(i).initial_loss-ref.objective(1))<1e-9);
            assert(abs(h(i).objective(1)-ref.objective(1)-h(i).ratio*nnz(Y))<1e-9);
            assert(all(diff(h(i).objective)<=1e-9));
        end
        [q,other]=mlpc_penalty_v8(X,Y,Q,1-V,arm{1},103,h(idx).ratio,4);
        assert(isequal(p.model,q.model)&&isequal(h(idx).objective,other.objective));
        [S,H]=mlpc_infer(p,Q);
        assert(isequal(H,mlpc_decide(S,p.rule)));
        [~,value]=mlpc_calibrate(Y,S,V);
        assert(abs(value-p.validation_score)<1e-12);
        if ~strcmp(p.model.opt.penalty,'ridge')
            [theta,W,reg]=mlpc_selectors(p.model);
            for name={'A','B','C'}
                k=name{1};
                assert(norm(W.(k).*theta.(k)-p.model.(k),'fro')<1e-9);
                assert(max(abs(sum(theta.(k).^p.model.opt.q,2)-1))<1e-9);
                pair=reg.(k);assert(abs(diff(pair))<1e-9*max(1,pair(1)));
            end
        end
        for i=1:3
            names={'A','B','C'};A=p.model.(names{i});active=any(A,2);
            assert(abs(h(idx).stats(1,i)-mean(~active))<1e-12);
            if any(active)
                expected=1-nnz(A)/(sum(active)*size(A,2));
                assert(abs(h(idx).stats(2,i)-expected)<1e-12);
                assert(h(idx).stats(3,i)>=1/size(A,2)-1e-12&&h(idx).stats(3,i)<=1+1e-12);
            end
        end
    end
end
disp('PASS V8 matched initial costs, original ridge predictions, selector identities and calibration.');
if nargin>0,replay(out);end
end

function replay(out)
root=fileparts(fileparts(mfilename('fullpath')));
allRows=read_rows(out,'penalty_fits.csv','%s%s%d%s',18);
c=read_rows(out,'penalty_candidates.csv','%s%s%d%s',19);
cData=[c{5:end}];assert(size(cData,1)==600);
summary=read_rows(out,'penalty_summary.csv','%s%s%s',15);
assert(numel(summary{1})==45);
recorded=[allRows{5:end}];assert(size(recorded,1)==150);
for name={'birds','emotions','genbase'}
    d=load(fullfile(root,'data',[name{1} '.mat']),'X','Y');
    for block={'v7','v8'}
        for j=1:5
            [I,J,T]=v4_split(name{1},j,block{1},size(d.X,1));
            for arm={'p22','p21','p12','p11','ridge'}
                id=strcmp(allRows{1},name{1}) & strcmp(allRows{2},block{1}) & ...
                    allRows{3}==j & strcmp(allRows{4},arm{1});
                assert(nnz(id)==1);
                file=sprintf('%s_%s_%d_%s.mat',name{1},block{1},j,arm{1});
                z=load(fullfile(out,'penalty',file));
                assert(isequal(z.I,I)&&isequal(z.J,J)&&isequal(z.T,T)&&strcmp(z.tag,arm{1}));
                assert(isequal(z.H,mlpc_decide(z.S,z.rule))&&isequal([z.h.ratio],[.001 .01 .1 1]));
                [~,idx]=max([z.h.quality]);assert(idx==z.ix);
                candidate=strcmp(c{1},name{1}) & strcmp(c{2},block{1}) & ...
                    c{3}==j & strcmp(c{4},arm{1});
                assert(nnz(candidate)==4);
                for a=1:numel(z.h)
                    u=z.h(a);
                    rc=candidate & cData(:,1)==a;assert(nnz(rc)==1);
                    expected=[a u.ratio u.lambda u.quality u.n_iter u.initial_loss ...
                        u.objective(1) u.loss u.objective(end) a==idx reshape(u.stats',1,[])];
                    assert(close_enough(cData(rc,:),expected));
                    assert(all(isfinite(u.objective))&&all(diff(u.objective)<=1e-8));
                    assert(abs(u.objective(1)-u.initial_loss-u.ratio*nnz(d.Y(I,:)))<1e-8);
                    assert(numel(u.objective)==1+u.n_iter&&u.n_iter<=36);
                end
                m=mlpc_metrics(d.Y(T,:),z.S,z.H);h=z.h(idx);
                row=[idx h.ratio h.lambda h.quality m.acc m.auc m.macro m.micro m.auc_label reshape(h.stats',1,[])];
                assert(all(isfinite(row))&&max(abs(row-recorded(id,:)))<1e-10);
            end
        end
    end
end
for i=1:numel(summary{1})
    rows=strcmp(allRows{1},summary{1}{i}) & strcmp(allRows{4},summary{3}{i});
    if ~strcmp(summary{2}{i},'all'),rows=rows & strcmp(allRows{2},summary{2}{i});end
    expected=[nnz(rows) mean(recorded(rows,5:end),1)];
    assert(any(rows)&&close_enough(cellfun(@(a)a(i),summary(4:end)),expected));
end
disp('PASS V8 150 penalty predictions, 600 matched objective histories and 45 means.');
end

function rows=read_rows(out,name,pattern,count)
f=fopen(fullfile(out,name),'r');
assert(f>0);
closer=onCleanup(@()fclose(f)); %#ok<NASGU>
fgetl(f);rows=textscan(f,[pattern repmat('%f',1,count)],'Delimiter',',');
end

function ok=close_enough(x,y)
ok=all(abs(x-y)<=1e-10*max(1,abs(y)) | (isnan(x) & isnan(y)));
end
