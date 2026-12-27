function summarize_recovery_v8(out,diagnostics)
%SUMMARIZE_RECOVERY_V8 Audit the paired V8 results and write summaries.
% Call without diagnostics to audit the CSVs without rerunning the fits.
if nargin<1,out=fullfile('rerun','v8');end
path=fullfile(out,'recovery_exposure.csv');
if nargin>1,write_exposure(path,diagnostics);end
ref=fullfile(fileparts(fileparts(mfilename('fullpath'))),'results','v7');
metrics={'A_support_f1','B_support_f1','C_support_f1','C_magnitude_auc',...
    'B_inactive_f1','probe_rel_rmse','train_rel_rmse','iterations'};
get=@(folder,tag)read_rows(fullfile(folder,['recovery_' tag '.csv']),metrics,50);
v7=[get(ref,'new');get(ref,'figure');get(ref,'nominal');get(ref,'stress');get(out,'new_v7')];
v8=[get(out,'new');get(out,'figure');get(out,'nominal');get(out,'stress')];
v7=sortrows(v7,[1 2 3]);v8=sortrows(v8,[1 2 3]);
assert(isequal(v7(:,1:7),v8(:,1:7)));
key=v8(:,1:3);seed=key(:,1);fresh=seed>=38401;
expected=[1:5 501:505 601:605 21301:21310 23501:23510 32901:32910 38401:38415]';
assert(size(key,1)==240 && isequal(unique(seed),expected));
assert(size(unique(key,'rows'),1)==240 && all(ismember(key(:,2),[1 2])));
assert(isequal(v8(:,4)==1,ismember(seed,601:605)));
assert(isequal(v8(:,5),v8(:,6)) && all(v8(:,5)==2-(key(:,2)==2 & key(:,3)==1)));
assert(all(v8(key(:,2)==1,7)==1e-3) && all(v8(key(:,2)==2,7)==1e-8));
plain=sortrows(get(out,'plain'),[1 2 3]);
assert(isequal(plain(:,1:7),v8(fresh,1:7)));
control=NaN(size(v8));control(fresh,:)=plain;
diag=read_exposure(path,key,v8(:,10));
fields={'C_exposed_f1','truth_exposed','fit_exposed','B_permuted_f1','B_group_permuted_f1'};
blocks={'historical','new','all'};groups={~fresh,fresh,true(size(seed))};
penalties={'exclusive','ridge'};
fid=fopen(fullfile(out,'recovery_summary.csv'),'w');assert(fid>=0);
cleanup=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'block,panel,penalty,metric,pairs,v7,v8,delta,sd_delta,improved,worsened,plain\n');
for b=1:numel(groups)
    for panel=0:2
        for j=1:2
            select=groups{b} & (panel==0|key(:,2)==panel) & key(:,3)==j;
            for k=1:numel(metrics)
                use=select;
                if strcmp(metrics{k},'B_inactive_f1'),use=select & key(:,2)==2;end
                if ~any(use),continue;end
                before=v7(use,7+k);after=v8(use,7+k);
                assert(all(isfinite([before;after])));
                delta=after-before;change=delta;
                if k>=6,change=-delta;end
                fprintf(fid,'%s,%d,%s,%s,%d,%.12g,%.12g,%.12g,%.12g,%d,%d,%.12g\n',...
                    blocks{b},panel,penalties{j},metrics{k},nnz(use),mean(before),mean(after),...
                    mean(delta),std(delta),sum(change>1e-10),sum(change < -1e-10),mean(control(use,7+k)));
            end
            for k=1:numel(fields)
                fprintf(fid,'%s,%d,%s,%s,%d,NaN,%.12g,NaN,NaN,NaN,NaN,NaN\n',...
                    blocks{b},panel,penalties{j},fields{k},nnz(select),mean(diag(select,k)));
            end
        end
    end
end
end

function write_exposure(path,rows)
fid=fopen(path,'w');assert(fid>=0);
cleanup=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'%s\n',strjoin(fieldnames(rows)',','));
for i=1:numel(rows)
    x=struct2cell(rows(i));
    fprintf(fid,'%d,%d,%s,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g\n',x{:});
end
end

function x=read_exposure(path,key,f1)
fid=fopen(path,'r');assert(fid>=0);
cleanup=onCleanup(@()fclose(fid)); %#ok<NASGU>
r=textscan(fid,'%f%f%s%f%f%f%f%f%f','Delimiter',',','HeaderLines',1);
assert(all(ismember(r{3},{'exclusive','ridge'})));
z=sortrows([r{1:2},1+strcmp(r{3},'ridge'),r{4:end}],[1 2 3]);
assert(isequal(z(:,1:3),key) && all(abs(z(:,4)-f1)<1e-10));
x=z(:,5:end);
assert(all(x(:)>=0 & x(:)<=1));
assert(all(x(key(:,2)==1,2)==1) && all(x(key(:,2)==2,2)<1));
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
assert(all(a.objective_end<=a.objective_start & isfinite(a.objective_start)));
assert(all(a.C_support_f1>=0 & a.C_support_f1<=1 & a.probe_rel_rmse>=0));
assert(all(a.A_within_zero>=.75-1e-10 & a.B_within_zero>=2/3-1e-10 & a.C_within_zero>=.75-1e-10));
assert(all(a.A_group_zero==.4*(a.panel==2) & a.B_group_zero==.2*(a.panel==2) & a.C_group_zero==0));
assert(all(ismember(a.penalty,{'ridge','exclusive'})) && all(ismember(a.layout,{'figure','nominal'})));
Z=[a.seed,a.panel,1+strcmp(a.penalty,'ridge'),strcmp(a.layout,'nominal'),a.p,a.q,a.lambda];
for k=1:numel(metrics),Z(:,7+k)=a.(metrics{k});end
if isfield(a,'order')
    direct=strcmp(a.order,'ordered');changed=strcmp(a.order,'permuted');
    assert(all(direct|changed)&&isequaln(Z(direct,:),Z(changed,:)));
    assert(isequal(a.objective_start(direct),a.objective_start(changed)) && ...
        isequal(a.objective_end(direct),a.objective_end(changed)));
    Z=Z(direct,:);
end
end
