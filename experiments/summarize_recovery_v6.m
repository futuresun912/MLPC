function summarize_recovery_v6(out)
%SUMMARIZE_RECOVERY_V6 Match both penalties by seed, layout and panel.
% Read the complete V5 historical controls and the newly refitted controls.
% Count each draw once. Differences compare V6-50 to V5. A win indicates
% higher F1/AUC, lower RMSE or fewer sweeps. No significance test is implied.
if nargin<1,out=fullfile('rerun','v6');end
root=fullfile(fileparts(fileparts(mfilename('fullpath'))),'results');
v3=fullfile(root,'v3');v5=fullfile(root,'v5');
names={'A_support_f1','B_support_f1','C_support_f1','C_magnitude_auc',...
    'B_inactive_f1','probe_rel_rmse','train_rel_rmse','iterations'};
M=cell(1,4);
for j=1:4
    if j<=2
        ver=num2str(1+2*j);
        if j==1
            stress=fullfile(v3,'recovery_stress.csv');
            nominal=fullfile(v3,'recovery_nominal.csv');
        else
            stress=fullfile(v5,'stress5.csv');
            nominal=fullfile(v5,'nominal5.csv');
        end
        paths={fullfile(out,['recovery_fresh_v' ver '.csv']),...
            fullfile(v5,['main' ver '.csv']),stress,nominal};
        cap=250;
    else
        cap=50+200*(j==4);
        stem=fullfile(out,sprintf('recovery_%d_',cap));
        paths={[stem 'figure.csv'],[stem 'stress.csv'],[stem 'nominal.csv']};
    end
    V=[];
    for k=1:numel(paths)
        V=[V;read_rows(paths{k},names,cap)]; %#ok<AGROW>
    end
    M{j}=sortrows(V,[1 2 3]);
    if j>1,assert(isequal(M{1}(:,1:7),M{j}(:,1:7)));end
end
key=M{1}(:,1:3);seed=key(:,1);
expected=[1:5 501:505 601:605 21301:21310 23501:23510]';
assert(size(key,1)==140 && isequal(unique(seed),expected));
assert(size(unique(key,'rows'),1)==140);
assert(isequal(M{3}(:,end),min(50,M{4}(:,end))));
blocks={'historical','fresh','all'};
groups={seed<23501,seed>=23501,true(size(seed))};
penalties={'exclusive','ridge'};
fid=fopen(fullfile(out,'recovery_summary.csv'),'w');assert(fid>=0);
cleanup=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['block,panel,penalty,metric,pairs,v3,v5,v6_50,v6_250,' ...
    'delta_50_vs_v5,sd_delta_50,improved_50,worsened_50\n']);
for b=1:numel(groups)
    for panel=0:2
        for j=1:2
            select=groups{b} & (panel==0|key(:,2)==panel) & key(:,3)==j;
            for k=1:numel(names)
                use=select;
                if strcmp(names{k},'B_inactive_f1'),use=select & key(:,2)==2;end
                if ~any(use),continue;end
                Z=zeros(nnz(use),4);
                for m=1:4,Z(:,m)=M{m}(use,7+k);end
                assert(all(isfinite(Z(:))));
                delta=Z(:,3)-Z(:,2);
                change=delta;
                if k>=6,change=-delta;end
                fprintf(fid,'%s,%d,%s,%s,%d,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%d,%d\n',...
                    blocks{b},panel,penalties{j},names{k},size(Z,1),mean(Z,1),...
                    mean(delta),std(delta),sum(change>1e-10),sum(change < -1e-10));
            end
        end
    end
end
end

function Z=read_rows(file,metrics,cap)
fid=fopen(file,'r');assert(fid>=0);
cleanup=onCleanup(@()fclose(fid)); %#ok<NASGU>
cols=strsplit(fgetl(fid),',');
raw=textscan(fid,repmat('%s',1,numel(cols)),'Delimiter',',');
for k=1:numel(cols)
    c=cols{k};a.(c)=raw{k};
    if ~ismember(c,{'layout','order','penalty'}),a.(c)=str2double(a.(c));end
end
assert(all(a.increases==0 & a.iterations<=cap & a.iterations>=1));
assert(all(a.A_within_zero>=.75-1e-10 & a.B_within_zero>=2/3-1e-10 & a.C_within_zero>=.75-1e-10));
assert(all(a.A_group_zero==.4*(a.panel==2) & a.B_group_zero==.2*(a.panel==2) & a.C_group_zero==0));
assert(all(ismember(a.penalty,{'ridge','exclusive'})) && all(ismember(a.layout,{'figure','nominal'})));
Z=[a.seed,a.panel,1+strcmp(a.penalty,'ridge'),strcmp(a.layout,'nominal'),a.p,a.q,a.lambda];
for k=1:numel(metrics),Z(:,7+k)=a.(metrics{k});end
if isfield(a,'order')
    direct=strcmp(a.order,'ordered');changed=strcmp(a.order,'permuted');
    assert(all(direct|changed)&&isequaln(Z(direct,:),Z(changed,:)));
    Z=Z(direct,:);
end
end
