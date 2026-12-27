function stress_penalty_v11(out)
%STRESS_PENALTY_V11 Initialization sensitivity on five fixed training sets.
% The smallest label core had one historical failure at fixed cost.
% Vary the warm-start seed only. No validation or test labels are used.
if nargin<1,out=fullfile('rerun','v11');end
if ~exist(out,'dir'),mkdir(out);end
root=fileparts(fileparts(mfilename('fullpath')));
d=load(fullfile(root,'data','emotions.mat'),'X','Y');
file=fullfile(out,'penalty_stress.csv');
fid=fopen([file '.tmp'],'w');assert(fid>=0);closer=onCleanup(@()fclose(fid));
fprintf(fid,['split,seed,index,ratio,empty_A,empty_B,empty_C,zero_A,zero_B,zero_C,'...
    'feasible,initial,final,steps\n']);
for j=1:5
    I=v4_split('emotions',j,'v11',size(d.X,1));
    for seed=62001:62020
        [~,h]=mlpc_penalty_v11(d.X(I,:),d.Y(I,:),[],[],'p22',seed);
        for k=1:numel(h)
            t=h(k);
            assert(isempty(t.validation)&&isempty(t.rule)&&all(t.start_zero==0));
            fprintf(fid,'%d,%d,%d',j,seed,k);
            fprintf(fid,',%.17g',[t.ratio,t.empty,t.z,t.feasible,t.objective(1),t.objective(end),t.steps]);
            fprintf(fid,'\n');
        end
    end
    fprintf('Training support stress split %d\n',j);
end
clear closer
movefile([file '.tmp'],file,'f');
end
