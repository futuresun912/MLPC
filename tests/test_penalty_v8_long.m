function test_penalty_v8_long(out)
%TEST_PENALTY_V8_LONG Check equal ratio and matching early trajectories.
% Use after run_penalty_v8(out) and run_penalty_v8_long(out).
if nargin<1,out=fullfile('rerun','v8');end
root=fileparts(fileparts(mfilename('fullpath')));
f=fopen(fullfile(out,'penalty_long.csv'),'r');assert(f>0);
closer=onCleanup(@()fclose(f)); %#ok<NASGU>
fgetl(f);
rows=textscan(f,['%s%s%d%s' repmat('%f',1,21)],'Delimiter',',');
values=[rows{5:end}];assert(isequal(size(values),[300 21]));
assert(all(isfinite(values(:,7)))&&all(values(:,7)>0));
for name={'birds','emotions','genbase'}
    d=load(fullfile(root,'data',[name{1} '.mat']),'X','Y');
    for block={'v7','v8'}
        for j=1:5
            [I,J,T]=v4_split(name{1},j,block{1},size(d.X,1));
            for arm={'p22','p21','p12','p11','ridge'}
                id=strcmp(rows{1},name{1}) & strcmp(rows{2},block{1}) & ...
                    rows{3}==j & strcmp(rows{4},arm{1});
                assert(nnz(id)==2);
                file=sprintf('%s_%s_%d_%s.mat',name{1},block{1},j,arm{1});
                short=load(fullfile(out,'penalty',file));
                long=load(fullfile(out,'penalty_long',file));
                [~,index]=max([short.h.quality]);assert(index==short.ix);
                short.h=short.h(index);prefix=short.h.objective;
                assert(short.h.ratio==long.h.ratio && short.h.lambda==long.h.lambda);
                assert(max(abs(long.h.objective(1:numel(prefix))-prefix))<1e-9*max(1,prefix(1)));
                for cap=[36 144]
                    if cap==36,z=short;else,z=long;end
                    row=id & values(:,2)==cap;assert(nnz(row)==1);
                    assert(isequal(z.I,I)&&isequal(z.J,J)&&isequal(z.T,T));
                    assert(isequal(z.H,mlpc_decide(z.S,z.rule)));
                    h=z.h;
                    assert(numel(h.objective)==h.n_iter+1 && h.n_iter<=cap);
                    assert(all(isfinite(h.objective))&&all(diff(h.objective)<=1e-8));
                    m=mlpc_metrics(d.Y(T,:),z.S,z.H);
                    expected=[h.ratio cap h.n_iter h.objective(end) h.loss h.quality ...
                        m.acc m.auc m.macro m.micro m.auc_label reshape(h.stats',1,[])];
                    reported=values(row,[1:6 8:end]);
                    assert(all(abs(reported-expected)<=1e-10*max(1,abs(expected)) | ...
                        (isnan(reported) & isnan(expected))));
                end
            end
        end
    end
end
disp('PASS V8 150 paired short/long fits, frozen ratios and trajectory prefixes.');
end
