function time_yeast_v4(out)
%TIME_YEAST_V4 Paired CPU cost of constructing all eight training channels.
% Run setup_mlpc and time_yeast_v4('rerun/v4') under Octave, single-threaded.
% MATLAB uses its native median for both paths. No acceleration is assumed.
% Excludes validation, threshold selection, sparse fitting and test inference.
root=fileparts(fileparts(mfilename('fullpath')));
if nargin<1,out=fullfile(root,'results','v4');end
if ~exist(out,'dir'),mkdir(out);end
d=load(fullfile(root,'data','yeast.mat'),'X','Y');
P=dlmread(fullfile(root,'protocol','yeast.csv'),',');
n=round(.6*size(P,1));
f=fopen(fullfile(out,'yeast_speed.csv'),'w');assert(f>=0);
cleanup=onCleanup(@()fclose(f)); %#ok<NASGU>
fprintf(f,['block,split,rows,reference_cpu_s,optimized_cpu_s,ratio,' ...
    'max_abs_feature_error,max_abs_neighbor_error,identical_state\n']);
% Warm up both paths on a common training subset, then alternate the order.
I=P(1:min(n,256),1);
for mode=[false true]
    mlpc_yeast_v4_map(d.X(I,:),struct(),d.Y(I,:),mode);
end
for j=1:size(P,2)
    I=P(1:n,j);X=d.X(I,:);Y=d.Y(I,:);
    order=1:2;if mod(j,2)==0,order=2:-1:1;end
    times=zeros(1,2);Z=cell(1,2);N=Z;state=Z;
    for k=order
        start=cputime;
        [Z{k},N{k},state{k}]=mlpc_yeast_v4_map(X,struct(),Y,k==2);
        times(k)=cputime-start;
    end
    diffZ=max(abs(Z{1}(:)-Z{2}(:)));diffN=max(abs(N{1}(:)-N{2}(:)));
    same=isequal(state{1},state{2});
    assert(diffZ==0 && diffN==0 && same && all(times>0));
    fprintf(f,'main,%d,%d,%.12g,%.12g,%.12g,%.12g,%.12g,%d\n',...
        j,n,times(1),times(2),times(1)/times(2),diffZ,diffN,same);
    fprintf('Yeast %d %.3fs vs %.3fs, %.3fx, max error %.3g.\n',...
        j,times(1),times(2),times(1)/times(2),max(diffZ,diffN));
end
end
