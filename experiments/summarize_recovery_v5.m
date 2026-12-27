function summarize_recovery_v5(out)
%SUMMARIZE_RECOVERY_V5 Matched support and error means with paired counts.
% A win means a higher F1 or lower RMSE. Compare on identical draws, once
% per seed. Permutations repeat the same observations and are not pooled.
if nargin<1,out=fullfile('rerun','v5');end
root=fullfile(fileparts(fileparts(mfilename('fullpath'))),'results');
blocks={'main','fresh','permutation','nominal'};
seeds={1:5,21301:21310,501:505,601:605};
refs={'','','recovery_stress.csv','recovery_nominal.csv'};
data={'main','main','stress','nominal'};
metrics={'A_support_f1','B_support_f1','C_support_f1','B_inactive_f1','probe_rel_rmse','train_rel_rmse'};
lines={};
for j=1:numel(blocks)
    T=cell(1,3);
    for k=1:3
        ver=num2str(k+2);
        file=fullfile(out,[data{j} ver '.csv']);
        if j>=3 && k<3, file=fullfile(root,['v' ver],refs{j}); end
        T{k}=readfits(file);
    end
    for panel=1:2
        for pen={'exclusive','ridge'}
            V=zeros(numel(seeds{j}),numel(metrics),3);
            for k=1:3
                a=T{k};
                idx=a.panel==panel & strcmp(a.penalty,pen{1}) & ismember(a.seed,seeds{j});
                assert(isequal(a.seed(idx),seeds{j}'));
                if k==1
                    lambda=a.lambda(idx); layout=a.layout(idx);
                else
                    assert(isequal(a.lambda(idx),lambda) && isequal(a.layout(idx),layout));
                end
                for q=1:numel(metrics)
                    v=a.(metrics{q});
                    V(:,q,k)=v(idx);
                end
            end
            for q=1:numel(metrics)
                m=metrics{q};
                if panel==1 && strcmp(m,'B_inactive_f1'), continue; end
                z=squeeze(V(:,q,:));
                assert(all(isfinite(z(:))));
                d=z(:,3)-z(:,2);
                gain=d;
                if ~isempty(strfind(m,'rmse')),gain=-d;end %#ok<STREMP>
                lines{end+1}=sprintf('%s,%d,%s,%s,%d,%.12g,%.12g,%.12g,%.12g,%.12g,%d,%d',...
                    blocks{j},panel,pen{1},m,size(z,1),mean(z,1),mean(d),std(d),...
                    nnz(gain>1e-10),nnz(gain < -1e-10)); %#ok<AGROW>
            end
        end
    end
end
[fid,msg]=fopen(fullfile(out,'recovery_summary.csv'),'w');
if fid<0,error('MLPC:write','%s',msg);end
cleanup=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'block,panel,penalty,metric,pairs,v3,v4,v5,delta_vs_v4,paired_sd,improved_vs_v4,worsened_vs_v4\n');
fprintf(fid,'%s\n',lines{:});
end

function a=readfits(path)
% Parse the unquoted numerical and categorical output of run_sparse_recovery.
[fid,msg]=fopen(path,'r');
if fid<0,error('MLPC:read','%s',msg);end
cleanup=onCleanup(@()fclose(fid)); %#ok<NASGU>
names=strsplit(fgetl(fid),',');
raw=textscan(fid,repmat('%s',1,numel(names)),'Delimiter',',');
use=true(size(raw{1}));
idx=find(strcmp(names,'order'));
if ~isempty(idx), use=strcmp(raw{idx},'ordered'); end
for i=1:numel(names)
    col=raw{i}(use);
    if ~any(strcmp(names{i},{'order','penalty','layout'})), col=str2double(col); end
    a.(names{i})=col;
end
assert(all(a.increases==0 & a.iterations<=250));
assert(all(a.A_within_zero>=.75-1e-10 & a.B_within_zero>=2/3-1e-10 & a.C_within_zero>=.75-1e-10));
assert(all(a.A_group_zero==.4*(a.panel==2) & a.B_group_zero==.2*(a.panel==2) & a.C_group_zero==0));
end
