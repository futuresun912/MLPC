function [rule,value,metrics]=mlpc_calibrate(Ytrain,S,Yval)
%MLPC_CALIBRATE Small deterministic validation-only threshold search.
% Only a global threshold and a shared frequency exponent are fitted.
% No score changes are used for either AUC.
if size(S,2)~=size(Ytrain,2)||~isequal(size(S),size(Yval))
    error('MLPC:shape','Target and score dimensions must agree.');
end
Yval=full(double(Yval)); f=mean(Ytrain,1)+.01;
force=all(any(Ytrain,2)); best=-inf;
prior=f/mean(f);
for alpha=[0 .20 .40]
    for base=[.05 .075 .10 .125 .15 .175 .20 .225 .25 .275 .30 .325 .35 .375 .40 .425 .45 .475 .50 .55 .60 .65]
        th=base*prior.^alpha;
        candidate=struct('threshold',th,'atleastone',force,'base',base,'alpha',alpha);
        H=mlpc_decide(S,candidate);
        hits=Yval.*H; den=Yval+H;
        acc=mean(sum(hits,2)./max(sum(den-hits,2),1));
        macro=mean(2*sum(hits,1)./max(1,sum(den,1)));
        micro=2*sum(hits(:))/max(1,sum(den(:)));
        quality=acc+macro+micro;
        if quality>best
            best=quality; rule=candidate;
        end
    end
end
metrics=mlpc_metrics(Yval,S,mlpc_decide(S,rule));
value=(best+metrics.auc)/4;
end
