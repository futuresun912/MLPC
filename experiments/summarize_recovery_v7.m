function summarize_recovery_v7(out)
%SUMMARIZE_RECOVERY_V7 Audit V7 against V6 and the no-conditioning ablation.
% Panel 0 pools both panels. Count each permutation pair once. Positive
% differences favor V7 for support and AUC, negative ones for error/cost.
% delta_marginal and its win/loss counts compare V7 minus the ablation.
if nargin<1,out=fullfile('rerun','v7');end
ref=fullfile(fileparts(fileparts(mfilename('fullpath'))),'results','v6');
metrics={'A_support_f1','B_support_f1','C_support_f1','C_magnitude_auc',...
    'B_inactive_f1','probe_rel_rmse','train_rel_rmse','iterations'};
v6=read_rows(fullfile(out,'recovery_new_v6.csv'),metrics,50);
v7=read_rows(fullfile(out,'recovery_new.csv'),metrics,50);
ablation=read_rows(fullfile(out,'recovery_new_marginal.csv'),metrics,50);
assert(isequal(v6(:,1:7),v7(:,1:7),ablation(:,1:7)));
assert(isequal(unique(v7(:,1)),(32901:32910)') && size(v7,1)==40);
for suffix={'figure','stress','nominal'}
    name=[suffix{1} '.csv'];
    x=read_rows(fullfile(ref,['recovery_50_' name]),metrics,50);
    y=read_rows(fullfile(out,['recovery_' name]),metrics,50);
    z=read_rows(fullfile(out,['recovery_' suffix{1} '_marginal.csv']),metrics,50);
    v6=[v6;x];v7=[v7;y];ablation=[ablation;z]; %#ok<AGROW>
end
v6=sortrows(v6,[1 2 3]);v7=sortrows(v7,[1 2 3]);
assert(isequal(v6(:,1:7),v7(:,1:7)));
key=v7(:,1:3);seed=key(:,1);
expected=[1:5 501:505 601:605 21301:21310 23501:23510 32901:32910]';
assert(size(key,1)==180 && isequal(unique(seed),expected));
assert(size(unique(key,'rows'),1)==180);
assert(all(ismember(key(:,2),[1 2])));
assert(isequal(v7(:,4)==1,ismember(seed,601:605)));
assert(isequal(v7(:,5),v7(:,6)) && all(v7(:,5)==2-(key(:,2)==2 & key(:,3)==1)));
assert(all(v7(key(:,2)==1,7)==1e-3) && all(v7(key(:,2)==2,7)==1e-8));
ablation=sortrows(ablation,[1 2 3]);
fresh=seed>=32901;
assert(isequal(v7(:,1:7),ablation(:,1:7)));
blocks={'historical','new','all'};
groups={~fresh,fresh,true(size(seed))};
penalties={'exclusive','ridge'};
fid=fopen(fullfile(out,'recovery_summary.csv'),'w');assert(fid>=0);
cleanup=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['block,panel,penalty,metric,pairs,v6,v7,delta_v6,sd_delta,' ...
    'improved,worsened,marginal,delta_marginal,sd_delta_marginal,' ...
    'improved_marginal,worsened_marginal\n']);
for b=1:numel(groups)
    for panel=0:2
        for j=1:2
            select=groups{b} & (panel==0|key(:,2)==panel) & key(:,3)==j;
            for k=1:numel(metrics)
                use=select;
                if strcmp(metrics{k},'B_inactive_f1'),use=select & key(:,2)==2;end
                if ~any(use),continue;end
                before=v6(use,7+k);after=v7(use,7+k);
                assert(all(isfinite([before;after])));
                delta=after-before;
                change=delta;
                if k>=6,change=-delta;end
                extra=ablation(use,7+k);assert(all(isfinite(extra)));
                contrast=after-extra;
                if k>=6,contrast=-contrast;end
                fprintf(fid,'%s,%d,%s,%s,%d,%.12g,%.12g,%.12g,%.12g,%d,%d,%.12g,%.12g,%.12g,%d,%d\n',...
                    blocks{b},panel,penalties{j},metrics{k},nnz(use),mean(before),mean(after),...
                    mean(delta),std(delta),sum(change>1e-10),sum(change < -1e-10),mean(extra),...
                    mean(after-extra),std(contrast),sum(contrast>1e-10),sum(contrast < -1e-10));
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
