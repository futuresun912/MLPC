function score_personal_v9(out,names,blocks,splits)
%SCORE_PERSONAL_V9 Replay the validation-only gain and the V8 decision rule.
% cache_personal_v9(out) must have written the V8 components into out.
if nargin<2,names={'birds','emotions','genbase','medical','yeast','rcv1s2'};end
if nargin<3,blocks={'v8','v9'};end
if nargin<4,splits=1:5;end
root=fileparts(fileparts(mfilename('fullpath')));
for key=names
    name=key{1};d=load(fullfile(root,'data',[name '.mat']),'Y');
    for block=blocks
        b=block{1};
        for j=splits
            [I,J,T]=v4_split(name,j,b,size(d.Y,1));
            Y=full(double(d.Y(I,:)));V=full(double(d.Y(J,:)));
            a=1:numel(J);t=numel(J)+(1:numel(T));
            for mode={'joint','global','local'}
                file=fullfile(out,sprintf('%s_%s_%d_%s',name,b,j,mode{1}));
                if exist([file '.csv'],'file'),continue;end
                z=load([file '.mat']);
                assert(size(z.U,1)==numel(J)+numel(T));
                z.pool(z.near==0,:)=0;
                [g,score,loss]=mlpc_gain_v9(z.U(a,:),z.L(a,:),z.pool(a,:),V);
                assert(diff(loss)<=1e-12);
                [rule,quality]=mlpc_calibrate(Y,score,V);
                if g==1,assert(isequal(rule,z.old));end
                R=z.U(t,:)+z.L(t,:);S=R;
                if g~=1,S=z.U(t,:)+(z.pool(t,:)+g*(z.L(t,:)-z.pool(t,:)));end
                scores={S,R};rules={rule,z.old};
                arms={mode{1},['v8_' mode{1}]};
                if strcmp(mode{1},'joint')
                    scores=[scores {z.U(t,:),z.U(t,:)+z.pool(t,:)}]; %#ok<AGROW>
                    rules=[rules {rule,rule}];arms=[arms {'drop','pool'}]; %#ok<AGROW>
                end
                % Outcomes are read only after the scores and rules are frozen.
                A=full(double(d.Y(T,:)));
                fid=fopen([file '.tmp'],'w');assert(fid>=0);
                guard=onCleanup(@()fclose(fid));
                fprintf(fid,['dataset,block,split,arm,fit_gain,fit_before,fit_after,fit_quality,'...
                    'A,B,C,base,alpha,acc,auc,macro,micro,auc_label,mse,changed\n']);
                for k=1:numel(scores)
                    F=scores{k};r=rules{k};H=mlpc_decide(F,r);m=mlpc_metrics(A,F,H);
                    fprintf(fid,'%s,%s,%d,%s',name,b,j,arms{k});
                    fprintf(fid,',%.17g',[g,loss,quality,z.within,r.base,r.alpha,m.acc,m.auc,...
                        m.macro,m.micro,m.auc_label,mean((A(:)-F(:)).^2),nnz(any(H~=mlpc_decide(S,rule),2))]);
                    fprintf(fid,'\n');
                end
                clear guard
                movefile([file '.tmp'],[file '.csv'],'f');
            end
        end
    end
end
end
