function stats=diagnose_recovery_v10(rows,patterns)
%DIAGNOSE_RECOVERY_V10 Held-out coefficient risk on the same individuals.
% Compute only after training and alignment. Each projected coefficient map
% is invariant to the latent permutations. The shuffled control uses the
% square root of the expected squared error under a uniform permutation,
% not the expectation of a square root. No permutation sampling is needed.
assert(numel(rows)==numel(patterns));
stats=struct([]);
for i=1:numel(rows)
    W=maps(patterns(i).aligned);
    % The gain and effective prediction depend only on the fitted cores.
    % Column alignment cannot affect their reachable subspaces.
    [codes,gain]=mlpc_contrast_recovery_v10(patterns(i).aligned);
    Q=maps(patterns(i).aligned,codes);
    F=maps(patterns(i).truth);
    n=size(F,1);
    W0=bsxfun(@minus,W,mean(W,1));F0=bsxfun(@minus,F,mean(F,1));
    total=sum(F(:).^2);assert(total>0 && n>1);
    pooled=sum(F0(:).^2)+n*sum((mean(F,1)-mean(W,1)).^2);
    personal=sum(W0(:).^2);
    cross=sum(W0(:).*F0(:));
    original=norm(F-W,'fro')/sqrt(total);
    assert(abs(original-rows(i).probe_rel_rmse)<1e-9);
    assert(abs(original^2-(pooled+personal-2*cross)/total)<1e-9);
    adjusted=norm(Q-F,'fro')/sqrt(total);
    assert(abs(adjusted^2-(pooled+gain^2*personal-2*gain*cross)/total)<1e-9);
    stats(i)=struct('seed',rows(i).seed,'layout',rows(i).layout,...
        'panel',rows(i).panel,'penalty',rows(i).penalty,'stage',rows(i).stage,...
        'probe_rel_rmse',original,'pooled_rel_rmse',sqrt(pooled/total),...
        'permuted_rel_rms',sqrt((pooled+personal)/total),...
        'contrast_power',personal/total,'contrast_cross',cross/total,...
        'truth_contrast_power',sum(F0(:).^2)/total,...
        'contrast_gain',gain,'adjusted_rel_rmse',adjusted); %#ok<AGROW>
end
end

function W=maps(m,D)
if nargin<2,D=bsxfun(@plus,m.B(1:end-1,:),m.B(end,:));end
r=size(m.A,2);s=size(m.B,2);d=size(m.C,1);
% Independent per-channel construction rather than reshaping the full TT.
W=zeros(size(m.B,1)-1,size(m.A,1)*d);
for j=1:s
    basis=m.A*m.C(:,(j-1)*r+(1:r))';
    W=W+D(:,j)*basis(:)';
end
end
