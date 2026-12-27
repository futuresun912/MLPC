function choices=rank_shortlist_v3(name,mode,seed)
%RANK_SHORTLIST_V3 Fixed candidate list shared with refitting.
assert(any(strcmp(name,{'genbase','medical','yeast'})));
if strcmp(name,'yeast')
    choices={struct('cut',79,'gamma',[6 6],'mix',.3,'warm_lambda',.1,'max_iter',1),...
             struct('cut',79,'gamma',[4 4],'mix',.3,'warm_lambda',.1,'max_iter',2)};
elseif strcmp(name,'medical')
    choices={struct('exponent',.5,'warm_lambda',1,'weight',1,'gain',1,'max_iter',2),...
             struct('exponent',1,'warm_lambda',1,'weight',1,'gain',.5,'max_iter',3)};
else
    choices={struct('exponent',.5,'warm_lambda',.25,'weight',1,'gain',0,'max_iter',3),...
             struct('exponent',1,'warm_lambda',.25,'weight',0,'gain',0,'max_iter',5)};
end
for i=1:numel(choices),choices{i}.mode=mode;choices{i}.seed=seed;end
end
