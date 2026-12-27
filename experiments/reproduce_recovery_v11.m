function reproduce_recovery_v11(out,records)
%REPRODUCE_RECOVERY_V11 Generate paired Figure 3 diagnostics.
% setup_mlpc; reproduce_recovery_v11(fullfile('rerun','v11'))
% python tools/audit_recovery_v11.py --directory rerun/v11
% Optionally supply concatenated run_recovery_v11 output to reuse batches.
if nargin<1,out=fullfile('rerun','v11');end
if nargin<2
    records=[run_recovery_v11(62501:62520,'figure'),...
        run_recovery_v11(63501:63510,'nominal'),...
        run_recovery_v11(56501:56515,'figure')];
end
assert(numel(records)==720);
if ~isfolder(out),mkdir(out);end
fid=fopen(fullfile(out,'recovery_pairs.csv'),'w');assert(fid>=0);
guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fields=fieldnames(records);
fprintf(fid,'%s\n',strjoin(fields',','));
for j=1:numel(records)
    values=struct2cell(records(j));
    fprintf(fid,'%d,%s,%d,%s',values{1:4});
    fprintf(fid,',%.15g',values{5:end});
    fprintf(fid,'\n');
end
end
