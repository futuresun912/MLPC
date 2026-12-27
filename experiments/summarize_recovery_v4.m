function summarize_recovery_v4(out,ref)
%SUMMARIZE_RECOVERY_V4 Matched changes, both controls and per-seed counts.
% Mean differences are V4 minus V3. In the last two columns a lower
% relative error counts as an improvement, a higher F1 as an improvement.
% The stress permutations are repeated observations. Count each seed once.
root=fileparts(fileparts(mfilename('fullpath')));
if nargin<1,out=fullfile(root,'results','v4');end
if nargin<2,ref=fullfile(root,'results','v3');end
blocks={'main','fresh','permutation','nominal'};
seeds={1:5,9101:9110,501:505,601:605};
files={'recovery.csv','recovery_fresh.csv','recovery_stress.csv','recovery_nominal.csv'};
metrics={'A_support_f1','B_support_f1','C_support_f1','B_inactive_f1','probe_rel_rmse','train_rel_rmse'};
lines={};
for j=1:numel(blocks)
    old=fullfile(ref,files{j});
    if j==2, old=fullfile(out,'recovery_v3_fresh.csv'); end
    a=readfits(old);
    b=readfits(fullfile(out,files{j}));
    for panel=1:2
        for pen={'exclusive','ridge'}
            ia=a.panel==panel & strcmp(a.penalty,pen{1});
            ib=b.panel==panel & strcmp(b.penalty,pen{1});
            assert(isequal(a.seed(ia),seeds{j}') && isequal(b.seed(ib),seeds{j}'));
            assert(isequal(a.layout(ia),b.layout(ib)) && isequal(a.lambda(ia),b.lambda(ib)));
            for k=1:numel(metrics)
                m=metrics{k};
                if panel==1 && strcmp(m,'B_inactive_f1'), continue; end
                v=a.(m); v=v(ia);
                w=b.(m); w=w(ib);
                assert(all(isfinite(v)) && all(isfinite(w)));
                d=w-v; improve=d;
                if ~isempty(strfind(m,'rmse')), improve=-d; end %#ok<STREMP>
                lines{end+1}=sprintf('%s,%d,%s,%s,%d,%.12g,%.12g,%.12g,%.12g,%d,%d',...
                    blocks{j},panel,pen{1},m,numel(v),mean(v),mean(w),mean(d),...
                    std(d),nnz(improve>1e-10),nnz(improve < -1e-10)); %#ok<AGROW>
            end
        end
    end
end
[fid,msg]=fopen(fullfile(out,'recovery_summary.csv'),'w');
if fid<0,error('MLPC:write','%s',msg);end
cleanup=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'block,panel,penalty,metric,pairs,v3,v4,delta,paired_sd,improved,worsened\n');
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
