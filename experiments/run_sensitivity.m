function run_sensitivity(out)
%RUN_SENSITIVITY Fig. 6 grid on the first Birds validation set.
% Exploratory, not used to pick parameters for the main results.
root=fileparts(fileparts(mfilename('fullpath'))); if nargin<1, out=fullfile(root,'results'); end
if ~exist(out,'dir'), mkdir(out); end
data=load(fullfile(root,'data','birds.mat'),'X','Y');
P=dlmread(fullfile(root,'protocol','birds.csv'),',');
n=size(data.X,1); l=size(data.Y,2); a=round(.6*n);
I=P(1:a,1); V=P(a+1:round(.8*n),1);
p=struct('bias',1,'text',false,'transform',1);
[Z,N,p]=mlpc_features(data.X(I,:),p); [Q,U]=mlpc_features(data.X(V,:),p);
o=struct('max_iter',30,'neighbor_x',N,'seed',17,'warm_lambda',100);
f=fopen(fullfile(out,'sensitivity.csv'),'w'); assert(f>=0);
cleanup=onCleanup(@()fclose(f)); %#ok<NASGU>
fprintf(f,'sweep,r1,r2,lambda1,lambda2,validation_auc,validation_label_auc,iterations,objective_final\n');
for sweep=1:2
    if sweep==1
        x=round((1:10)*l/10); y=10:10:90;
    else
        x=10.^(-4:4); y=x;
    end
    for i=x
        for j=y
            if sweep==1
                o.r1=i; o.r2=j; o.lambda1=.01; o.lambda2=1;
            else
                o.r1=13; o.r2=30; o.lambda1=i; o.lambda2=j;
            end
            [m,h]=mlpc_fit(Z,data.Y(I,:),o);
            r=mlpc_metrics(data.Y(V,:),mlpc_predict(m,Q,U));
            fprintf(f,'%d,%d,%d,%.12g,%.12g,%.15g,%.15g,%d,%.15g\n',...
                sweep,o.r1,o.r2,o.lambda1,o.lambda2,r.auc,r.auc_label,h.n_iter,h.objective(end));
        end
        fprintf('Sweep %d, x=%g completed.\n',sweep,i);
    end
end
end
