function reproduce_recovery_v10(out,stats)
%REPRODUCE_RECOVERY_V10 Paired Figure 3 stages and map diagnostics.
%   setup_mlpc; reproduce_recovery_v10(fullfile('rerun','v10'))
%   python tools/audit_recovery_v10.py --directory rerun/v10
% An optional second argument assembles diagnostics from completed batches.
% The pilot (51001:51014) is excluded from all four evaluation blocks.
if nargin<1,out=fullfile('rerun','v10');end
if nargin<2
    stats=struct([]);
    for block={'fresh','nominal','archive','confirm'}
        label=block{1};layout='figure';
        switch label
            case 'fresh',seeds=53401:53415;
            case 'nominal',seeds=54401:54410;layout='nominal';
            case 'confirm',seeds=56501:56515;
            case 'archive',seeds=[38401:38415 45501:45515];
        end
        [rows,patterns]=run_recovery_v10(fullfile(out,['recovery_' label '.csv']),seeds,layout);
        m=diagnose_recovery_v10(rows,patterns);
        if isempty(stats),stats=m;else,stats=[stats m];end %#ok<AGROW>
    end
end
assert(numel(stats)==840);
fid=fopen(fullfile(out,'recovery_maps.csv'),'w');assert(fid>=0);
guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'%s\n',strjoin(fieldnames(stats)',','));
for j=1:numel(stats)
    a=struct2cell(stats(j));
    fprintf(fid,'%d,%s,%d,%s,%d',a{1:5});
    fprintf(fid,',%.12g',a{6:end});
    fprintf(fid,'\n');
end
end
