function support_penalty_v10(out,blocks)
%SUPPORT_PENALTY_V10 Additional training-only sensitivity on six-label data.
% No evaluation scores or labels enter this diagnostic. All five arms see
% the same grid. The pre-existing selection and Table IV results are fixed.
if nargin<1,out=fullfile('rerun','v10');end
if nargin<2,blocks={'v10','v9'};end
if ischar(blocks),blocks={blocks};end
if ~exist(out,'dir'),mkdir(out);end
root=fileparts(fileparts(mfilename('fullpath')));
d=load(fullfile(root,'data','emotions.mat'),'X','Y');
file=fullfile(out,'penalty_support.csv');
fid=fopen([file '.tmp'],'w');assert(fid>=0);closer=onCleanup(@()fclose(fid));
fprintf(fid,['dataset,block,split,arm,ratio,weight,initial,final,steps,'...
    'empty_A,empty_B,empty_C,zero_A,zero_B,zero_C,feasible\n']);
for key=reshape(blocks,1,[])
    b=key{1};
    for j=1:5
        I=v4_split('emotions',j,b,size(d.X,1));
        for tag={'p22','p21','p12','p11','ridge'}
            arm=tag{1};
            [~,h]=mlpc_penalty_v10(d.X(I,:),d.Y(I,:),[],[],arm,16+j,[1,1.25,1.5,2]);
            start=arrayfun(@(z)z.objective(1),h);
            if strcmp(arm,'p22'),base=start;end
            assert(all(abs(start-base)<1e-8*max(1,base)));
            for i=1:numel(h)
                t=h(i);assert(isempty(t.rule)&&isempty(t.validation));
                fprintf(fid,'emotions,%s,%d,%s',b,j,arm);
                fprintf(fid,',%.17g',[t.ratio,t.lambda,t.objective(1),t.objective(end),...
                    t.steps,t.empty,t.z,t.feasible]);
                fprintf(fid,'\n');
            end
        end
        fprintf('Sensitivity %s %d\n',b,j);
    end
end
clear closer
movefile([file '.tmp'],file,'f');
end
