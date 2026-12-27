function summarize_recovery_v9(out,diagnostics,control)
%SUMMARIZE_RECOVERY_V9 Validate paired runs, summarize by panel and draw.
% Calling with only the folder verifies the archived CSVs without refits.
% The paired SD is across seeds, averaging panels first in pooled rows.
% Fit counts and improved/worsened counts use individual paired panels.
if nargin<1,out=fullfile('rerun','v9');end
path=fullfile(out,'recovery_diagnostic.csv');
base=fullfile(out,'recovery_new_diagnostic_v8.csv');
if nargin>1
    write_diagnostics(path,diagnostics);
    write_diagnostics(base,control);
end
ref=fullfile(fileparts(fileparts(mfilename('fullpath'))),'results','v8');
metrics={'A_support_f1','B_support_f1','C_support_f1','C_magnitude_auc',...
    'B_inactive_f1','probe_rel_rmse','train_rel_rmse','iterations'};
get=@(folder,tag)read_rows(fullfile(folder,['recovery_' tag '.csv']),metrics,50);
v8=[get(ref,'new');get(ref,'figure');get(ref,'nominal');get(ref,'stress');get(out,'new_v8')];
v9=[get(out,'new');get(out,'figure');get(out,'nominal');get(out,'stress')];
v8=sortrows(v8,[1 2 3]);v9=sortrows(v9,[1 2 3]);
assert(isequal(v8(:,1:7),v9(:,1:7)));
key=v9(:,1:3);seed=key(:,1);fresh=seed>=45501;
expected=[1:5 501:505 601:605 21301:21310 23501:23510 32901:32910 38401:38415 45501:45515]';
assert(size(key,1)==300 && isequal(unique(seed),expected));
assert(size(unique(key,'rows'),1)==300 && all(ismember(key(:,2),[1 2])));
assert(isequal(v9(:,4)==1,ismember(seed,601:605)));
assert(isequal(v9(:,5),v9(:,6)) && all(v9(:,5)==2-(key(:,2)==2 & key(:,3)==1)));
assert(all(v9(key(:,2)==1,7)==1e-3) && all(v9(key(:,2)==2,7)==1e-8));
fields={'C_exposed_f1','truth_exposed','fit_exposed','B_permuted_f1','B_group_permuted_f1',...
    'B_group_permuted_sd','B_group_lift','candidate_edges','candidate_parameters',...
    'candidate_rank','redundant_edges'};
current=read_diagnostics(path,key,v9(:,10),fields);
previous=nan(size(current));
previous(fresh,:)=read_diagnostics(base,key(fresh,:),v8(fresh,10),fields);
legacy=fullfile(ref,'recovery_exposure.csv');
previous(~fresh,1:5)=read_diagnostics(legacy,key(~fresh,:),v8(~fresh,10),fields(1:5));
previous(~fresh,7)=v8(~fresh,10)-previous(~fresh,5);
assert(isequal(previous(:,2),current(:,2)));
metrics=[metrics fields];
blocks={'historical','new','all'};groups={~fresh,fresh,true(size(seed))};
penalties={'exclusive','ridge'};
fid=fopen(fullfile(out,'recovery_summary.csv'),'w');assert(fid>=0);
cleanup=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'block,panel,penalty,metric,pairs,seeds,v8,v9,delta,sd_seed_delta,improved,worsened\n');
for b=1:numel(groups)
    for panel=0:2
        for j=1:2
            select=groups{b} & (panel==0 | key(:,2)==panel) & key(:,3)==j;
            for k=1:numel(metrics)
                use=select;
                if strcmp(metrics{k},'B_inactive_f1'),use=select & key(:,2)==2;end
                if ~any(use),continue;end
                if k<=8
                    before=v8(use,7+k);after=v9(use,7+k);
                    assert(all(isfinite(before)));
                else
                    before=previous(use,k-8);after=current(use,k-8);
                end
                assert(all(isfinite(after)));
                delta=after-before;
                [~,~,group]=unique(seed(use));
                paired=accumarray(group,delta)./accumarray(group,1);
                wins=NaN;losses=NaN;
                if k<=8
                    direction=1;if k>=6,direction=-1;end
                    wins=sum(direction*delta>1e-10);losses=sum(direction*delta < -1e-10);
                end
                fprintf(fid,'%s,%d,%s,%s,%d,%d,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g\n',...
                    blocks{b},panel,penalties{j},metrics{k},nnz(use),numel(paired),mean(before),...
                    mean(after),mean(delta),std(paired),wins,losses);
            end
        end
    end
end
end

function write_diagnostics(path,rows)
fid=fopen(path,'w');assert(fid>=0);
cleanup=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'%s\n',strjoin(fieldnames(rows)',','));
for i=1:numel(rows)
    x=struct2cell(rows(i));
    fprintf(fid,'%d,%d,%s',x{1:3});
    fprintf(fid,',%.12g',x{4:end});
    fprintf(fid,'\n');
end
end

function x=read_diagnostics(path,key,f1,fields)
fid=fopen(path,'r');assert(fid>=0);
cleanup=onCleanup(@()fclose(fid)); %#ok<NASGU>
assert(isequal(strsplit(fgetl(fid),','),[{'seed','panel','penalty','C_support_f1'} fields]));
r=textscan(fid,['%f%f%s%f' repmat('%f',1,numel(fields))],'Delimiter',',');
assert(all(ismember(r{3},{'exclusive','ridge'})));
z=sortrows([r{1:2},1+strcmp(r{3},'ridge'),r{4:end}],[1 2 3]);
assert(isequal(z(:,1:3),key) && all(abs(z(:,4)-f1)<1e-10));
x=z(:,5:end);
assert(all(all(x(:,1:5)>=0 & x(:,1:5)<=1)));
assert(all(x(key(:,2)==1,2)==1) && all(x(key(:,2)==2,2)<1));
if numel(fields)>5
    assert(all(x(:,6)>=0 & x(:,6)<=.5) && all(abs(f1-x(:,5)-x(:,7))<1e-10));
    assert(all(x(:,8)>0 & x(:,8)<=33 & x(:,9)==40*x(:,8)));
    assert(all(x(:,10)>=0 & x(:,10)<=min(39*11,x(:,9))));
    assert(all(x(:,11)>=0 & x(:,11)<=x(:,8)));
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
