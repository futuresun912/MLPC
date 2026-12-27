function audit_recovery_v4(out)
%AUDIT_RECOVERY_V4 Separate paired ablation of the sample and edge updates.
% This diagnostic was designed after inspecting the earlier V4 tradeoff
% between C localization and probe error. A disjoint set of ten seeds
% compares both frozen recipes and a specified ablation. In the ablation,
% keep V4 sample initialization and kernel ridge scale, restore the V3
% common-route weight and turn off the repeat-edge discount. The primary
% comparison in summarize_recovery_v4 excludes all three diagnostic arms.
if nargin<1,out=fullfile('rerun','v4');end
if ~exist(out,'dir'),mkdir(out);end
seeds=10101:10110;
fits={run_recovery_v3('',seeds),run_recovery_v4('',seeds,false,'figure',true),...
      run_recovery_v4('',seeds)};
names={'v3','v4_with_v3_edges','v4'};
[fid,msg]=fopen(fullfile(out,'recovery_allocation.csv'),'w');
if fid<0,error('MLPC:write','%s',msg);end
cleanup=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['method,seed,panel,penalty,A_support_f1,B_support_f1,C_support_f1,' ...
    'B_inactive_f1,probe_rel_rmse,train_rel_rmse,iterations,increases\n']);
for i=1:numel(fits{1})
    a=fits{1}(i);
    for j=1:numel(fits)
        r=fits{j}(i);
        assert(a.seed==r.seed && a.panel==r.panel && strcmp(a.penalty,r.penalty));
        assert(r.increases==0 && r.iterations<=250 && isfinite(r.probe_rel_rmse));
        assert(r.A_within_zero>=.75 && r.B_within_zero>=2/3 && r.C_within_zero>=.75);
        fprintf(fid,'%s,%d,%d,%s,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%d,%d\n',...
            names{j},r.seed,r.panel,r.penalty,r.A_support_f1,r.B_support_f1,...
            r.C_support_f1,r.B_inactive_f1,r.probe_rel_rmse,r.train_rel_rmse,...
            r.iterations,r.increases);
    end
end
end
