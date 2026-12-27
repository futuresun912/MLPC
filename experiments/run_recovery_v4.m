function [rows,patterns]=run_recovery_v4(csvfile,seeds,stress,layout,legacy_edges,allocate,robust,sweeps,postfit,ridge)
%RUN_RECOVERY_V4 Learn sample clusters and sparse edges from X and Y.
%   setup_mlpc; run_recovery_v4('results/v4/recovery.csv',1:5)
% Keep V3's label estimator, sparsity budgets, shared edge mask,
% permutation alignment, restricted objective and 250-sweep cap. All
% non-default constants are simulation heuristics selected in a separate
% pilot on seeds 7101:7110 before paired evaluation on 9101:9110.
% These initialization changes apply only to the Fig. 3 reconstruction.
% The returned B and C contribute to the ordinary V3 objective without
% passing truth, label positions or sample order into the initializer.
% The optional fifth argument restores V3 edge allocation in a separate
% attribution diagnostic. It never selects between settings by test score.
% The optional allocation callback changes only group edge counts. It
% receives estimated signal powers, occupancy, the inferred common group,
% learned group memberships and edge budget. An eight-argument callback
% also receives estimated A, row-normalized responses and group indices.
% With robust=true, pass squared absolute first moments as group powers.
% The final argument scales ridge regularization in the initial dual solve.
if nargin<10,ridge=.25;end
if nargin<9,postfit=[];end
if nargin<8,sweeps=250;end
if nargin<7,robust=false;end
if nargin<6,allocate=[];end
if nargin<5,legacy_edges=false;end
if nargin<1,csvfile='';end
if nargin<2,seeds=1:5;end
if nargin<3,stress=false;end
if nargin<4,layout='figure';end
% Discounting the third and later channels leaves more room for weak
% routes. The edge covariance ridge uses a fraction of its mean diagonal.
opt=struct('sample',@init,'common',2.5,'discount',true,'ridge',ridge);
opt.allocate=allocate;opt.robust=robust;opt.sweeps=sweeps;opt.postfit=postfit;
if legacy_edges, opt.common=2; opt.discount=false; end
[rows,patterns]=run_recovery_v3(csvfile,seeds,stress,true,layout,opt);
end

function [B,clusters]=init(X,Y,H,nb,s,seed,cluster)
n=size(X,1); k=floor(s/3); scale=sqrt(sum(X.^2,2));
active=true(n,1);
activity=min(abs(H)/.8,1);
silence=mean(1-activity,1);
profile=bsxfun(@times,activity,.05+silence);
if nb>0
    % Score deviations from shared linear prediction using the exact
    % leave-one-out residual of ridge on row-normalized observations.
    % Winsorized latent responses mark rare local directions. The
    % residual leverage uses a square-root weighting of signal singular
    % values, interpolating between equal and variance weights.
    Z=bsxfun(@rdivide,Y,max(eps,scale));
    F=bsxfun(@rdivide,X,max(eps,scale));
    K=F*F';
    S=K+.3*eye(n);
    E=bsxfun(@rdivide,S\Z,diag(S\eye(n)));
    [U,V,~]=svd(E,'econ');
    cut=.1*(sqrt(n)+sqrt(size(Y,2))+2)/median(scale);
    w=diag(V).*(diag(V)>cut);
    if any(w), w=w/median(w(w>0)); end
    rare=mean(abs(H)<.6,1)>.30 & std(H,0,1)>1.5;
    energy=(U.^2)*sqrt(w)+.1*sum(profile.^2,2)+.02*sum(activity(:,rare).^2,2);
    [~,weak]=sort(energy); active(weak(1:nb))=false;
end
[B,clusters]=cluster(X,Y,H,nb,s,seed,true,active);
% Equalize the initial norm of every active local row. The common
% cluster also carries the global route. Center its local updates across
% channels to avoid accidental cancellation of that shared direction.
base=B(end,:)~=0;
for j=1:max(clusters)
    idx=clusters==j; cols=any(B(idx,:),1);
    R=B(idx,cols);
    if clusters(end)==j
        R=bsxfun(@minus,R,mean(R,2));
    end
    B(idx,cols)=bsxfun(@rdivide,R,max(sqrt(sum(R.^2,2)),eps))*sqrt(k);
end
B(end,base)=1.5;
end
