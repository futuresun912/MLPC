function S=mlpc_tail_v7_adjust(p,X,raw,previous)
%MLPC_TAIL_V7_ADJUST Calibrate novelty independently of the seen-class link.
% The V6 top class is frozen before measuring how well it explains X.
S=mlpc_cold_v7_apply(p,X,previous);
seen=p.count>0;
if ~any(seen) || isempty(S),return;end
B=sparse(X~=0);
len=max(1,full(sum(B,2)));
confidence=max(0,max(raw(:,seen),[],2));
evidence=full(B*p.readout)./sqrt(len);
few=seen & p.count<=2;
if any(few)
    density=(.1+full(B*p.rarity4))./len;
    strength=evidence(:,few).*(10*density./(1+confidence));
    low=raw(:,few);
    S(:,few)=low+max(0,.1-low).*(strength./(.01+strength));
end
regular=p.count>=3;
if any(regular)
    strength=evidence(:,regular)./(.3+confidence);
    u=raw(:,regular);
    u=u+max(0,.3-u).*(strength./(.15+strength));
    % Monotone rescaling within each label. Scores above .3 stay fixed.
    S(:,regular)=u./(1+6*max(0,1-max(0,u)/.3));
end
end
