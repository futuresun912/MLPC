function [out,patterns]=run_recovery_v11(seeds,layout,sweeps)
%RUN_RECOVERY_V11 Compare two C estimators and two sparse local gains.
% Each V9 initialization is fitted once per penalty. Stage 1 is V10,
% stage 2 changes C by residual reweighting, stage 3 attenuates V10 local
% rows alone, stage 4 combines both. All stages retain every mask.
if nargin<1,seeds=62501:62520;end
if nargin<2,layout='figure';end
if nargin<3,sweeps=50;end
meta=zeros(4*numel(seeds),5);counter=0;
[rows,patterns]=run_recovery_v9('',seeds,false,layout,sweeps,.25,@refit);
assert(counter==size(meta,1));
maps=diagnose_recovery_v10(rows,patterns);
out=struct([]);
for i=1:numel(rows)
    a=rows(i);d=maps(i);j=ceil(i/4);
    % V10's optional centered readout is included as a separate comparator.
    % It can mix sparse rows. Both V11 readouts use raw sparse TT cores.
    out(i)=struct('seed',a.seed,'layout',a.layout,'panel',a.panel,...
        'penalty',a.penalty,'stage',a.stage,'local_gain',1-.8*(a.stage>2),...
        'lambda',meta(j,1),'min_weight',meta(j,2),'max_weight',meta(j,3),...
        'weighted_start',meta(j,4),'weighted_end',meta(j,5),...
        'train_rel_rmse',a.train_rel_rmse,'probe_rel_rmse',a.probe_rel_rmse,...
        'pooled_rel_rmse',d.pooled_rel_rmse,'permuted_rel_rms',d.permuted_rel_rms,...
        'contrast_power',d.contrast_power,'contrast_cross',d.contrast_cross,...
        'truth_contrast_power',d.truth_contrast_power,...
        'old_gain',maps(4*j-3).contrast_gain,'old_readout',maps(4*j-3).adjusted_rel_rmse,...
        'A_within_zero',a.A_within_zero,'B_within_zero',a.B_within_zero,...
        'C_within_zero',a.C_within_zero,'C_support_f1',a.C_support_f1); %#ok<AGROW>
end

out=diagnose_recovery_v11(out,patterns);

    function [models,traces]=refit(fit,X,Y,o)
        [m,~]=fit(X,Y,o);
        [q,stats,p,v]=mlpc_recovery_v11(m,X,Y);
        w=p;w.B(1:end-1,:)=stats.gain*w.B(1:end-1,:);
        models=[p v w q];
        for k=1:4
            assert(isequal(models(k).A,m.A) && isequal(models(k).B~=0,m.B~=0)...
                && isequal(models(k).C~=0,m.C~=0));
        end
        counter=counter+1;
        meta(counter,:)=[stats.fit.lambda min(stats.weight) max(stats.weight)...
            stats.robust.objective(:)'];
        % The attenuation is a prediction transformation and has no
        % optimization trace. Record only its final training SSE there.
        traces=struct('objective',{stats.fit.objective,stats.robust.objective,...
            loss(w,X,Y),loss(q,X,Y)},'n_iter',{1,1,0,0});
    end
end

function value=loss(m,X,Y)
D=bsxfun(@plus,m.B(1:end-1,:),m.B(end,:));
value=norm(mlpc_contract(X*m.C,D,size(m.A,2))*m.A'-Y,'fro')^2;
end
