function run_sparse_controls(out,controls)
%RUN_SPARSE_CONTROLS Paired V2 ablations, with the complete shortlist and
% independent validation-based calibration for each ablated method.
% The ridge control retains the hard masks; it changes only the penalty.
if nargin<1,out=fullfile(fileparts(fileparts(mfilename('fullpath'))),'results','v2');end
if ~exist(out,'dir'),mkdir(out);end
if nargin<2,controls={'global','local','ridge','p21','p12','p11'};end
for control=controls
    dataset={'birds','emotions','genbase'};
    folder=fullfile(out,'predictions',control{1});
    for i=1:numel(dataset)
        run_sparse_benchmark(dataset{i},1:5,folder,control{1});
    end
    % Keep the three CSVs together. Full prediction records are private.
    path=fullfile(out,['control_' control{1} '.csv']);
    f=fopen(path,'w');assert(f>=0);cleanup=onCleanup(@()fclose(f));
    for i=1:numel(dataset)
        txt=fileread(fullfile(folder,[dataset{i} '.csv']));
        if i~=1,txt=txt(find(txt==10,1)+1:end);end
        fprintf(f,'%s',txt);
    end
    clear cleanup
end
end
