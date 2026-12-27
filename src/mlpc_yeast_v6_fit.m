function [p,h]=mlpc_yeast_v6_fit(X,Y,seed)
%MLPC_YEAST_V6_FIT Fit one V5 sparse TT and training-only score corrections.
% Parent candidates must occur in >95% of at least five rare positives.
% Frequency limits prevent almost-constant labels becoming proxies.
if nargin<3,seed=17;end
[p,h]=mlpc_yeast_v5_fit(X,Y,seed);
p.recipe='yeast6';
Y=full(double(Y));n=sum(Y,1);mu=p.offset;
cold=mu<.04;
p.link.sigma=std(Y,0,1).*(~cold);
p.link.parents=(Y'*Y > .95*n) & (cold & n>=5) & (mu'>.1 & mu'<.8);
p.link.shrink=.75;
p.link.poolGain=.2;
p.link.parentGain=.12;
end
