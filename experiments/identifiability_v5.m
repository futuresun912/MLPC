function [rows,draws]=identifiability_v5(csvfile,seeds)
%IDENTIFIABILITY_V5 Oracle diagnostic for the repeated-mask Fig. 3 simulation.
%   setup_mlpc; identifiability_v5('rerun/v5/identifiability.csv');
%   [rows,draws]=identifiability_v5('',1);
% Condition on X, the actual A and B, and the support of C. Integrate
% over independent N(0,1) coefficients on this support and observation
% noise of variance 0 (clean) or .01 (noisy). No original data, fitted
% parameters, or labels from any real-data benchmark enter the calculation.
%
% Each risk is the minimum expected squared error divided by the expected
% squared norm of the target, conditional on the above oracle information.
% For C this is ordinary squared coefficient error. For probe it is error
% predicting the noiseless signal on fresh N(0,I) features for the SAME
% individuals, equivalent to squared Frobenius error of the effective
% coefficient maps. A zero prediction gives 1. Oracle risks lower-bound
% expected errors without that extra information under the same generator.
% These ratios of expectations do not bound individual draws, the average
% probe_rel_rmse in run_synthetic, or support F1. The support is given here.
if nargin<1, csvfile=''; end
if nargin<2, seeds=[21301:21310 1:5]; end

% Use the canonical generator without reimplementing its RNG sequence.
% run_synthetic exposes X to its trainer callback and truth in its second
% output. The callback's one-sweep fits are discarded. Both penalties use
% the same draw, so retain just one record per seed and panel.
inputs={};
[meta,patterns]=run_synthetic('',seeds,'figure',@capture);
keep=find(strcmp({meta.penalty},'exclusive'));
assert(numel(keep)==2*numel(seeds) && numel(inputs)==numel(meta));
rows=struct([]);
draws=struct([]);
for t=1:numel(keep)
    i=keep(t);
    X=inputs{i};
    truth=patterns(i).truth;
    row=oracle(X,truth.A,truth.B,truth.C~=0,meta(i).seed,meta(i).panel);
    if t==1, rows=row; else, rows(t)=row; end %#ok<AGROW>
    if nargout>1
        draws(t).X=X; draws(t).truth=truth; %#ok<AGROW>
    end
end
if ~isempty(csvfile)
    folder=fileparts(csvfile);
    if ~isempty(folder) && ~isfolder(folder), mkdir(folder); end
    [fid,msg]=fopen(csvfile,'w');
    if fid<0, error('MLPC:write','%s',msg); end
    cleanup=onCleanup(@()fclose(fid)); %#ok<NASGU>
    fprintf(fid,'%s\n',strjoin(fieldnames(rows)',','));
    for t=1:numel(rows)
        values=struct2cell(rows(t));
        fprintf(fid,'%.15g',values{1});
        fprintf(fid,',%.15g',values{2:end});
        fprintf(fid,'\n');
    end
end
    function [model,history]=capture(design,response,opt)
        inputs{end+1}=design;
        opt.max_iter=1;
        [model,history]=mlpc_fit(design,response,opt);
    end
end

function row=oracle(X,A,B,mask,seed,panel)
% Write the unknown vector c with the feature index varying fastest.
% H_i(:,e)=A(:,a_e)*(B(i,b_e)+B(end,b_e)) for each active edge e.
% For individual i, the observation matrix is kron(H_i,X(i,:)).
% Orthogonal compression to col(H_i) preserves all signal and isotropic
% noise variance. Since X has independent rows, the compressed blocks have
% independent rows jointly (multiply each feature block by a right inverse
% of X to isolate the rows corresponding to each individual).
[n,d]=size(X);
assert(rank(X)==n && all(all(bsxfun(@eq,mask,mask(1,:)))));
[ia,ib]=ind2sub([size(A,2) size(B,2)],find(mask(1,:)));
sample=bsxfun(@plus,B(1:n,:),B(end,:));
blocks=cell(n,1); edges=cell(n,1);
for i=1:n
    H=bsxfun(@times,A(:,ia),sample(i,ib));
    edges{i}=orth(H)'*H;
    blocks{i}=kron(edges{i},X(i,:));
end
M=vertcat(blocks{:});
E=vertcat(edges{:});
[r,p]=size(M);
% The map from c to all effective coefficients has rank d*rank(E).
% Every null direction of this map also vanishes in M. The difference of
% ranks counts independent changes to the maps invisible on training X.
map_rank=d*rank(E);
assert(p==nnz(mask) && r<=map_rank && map_rank<=p);

% If M=U*S*V', the Gaussian posterior covariance is I-V*diag(w)*V',
% w_j=s_j^2/(s_j^2+variance). The clean case has w_j=1. The expected
% probe error is the trace of this covariance times G, the Gram matrix
% of the effective coefficient map. Use the thin SVD to avoid squaring
% the condition number. No regression on the particular draw of Y.
[~,S,V]=svd(M,'econ');
s=diag(S);
assert(numel(s)==r && s(end)>max(size(M))*eps(s(1)));
G=kron(sparse(E'*E),speye(d));
mass=sum(V.*(G*V),1)'/full(trace(G));
w=s.^2./(s.^2+.01);
row=struct('seed',seed,'panel',panel,'active_C',p,...
    'observation_rank',r,'C_nullity',p-r,'map_rank',map_rank,...
    'invisible_map_dim',map_rank-r,'C_clean_mse_fraction',1-r/p,...
    'C_noisy_mse_fraction',1-sum(w)/p,...
    'probe_clean_mse_fraction',1-sum(mass),...
    'probe_noisy_mse_fraction',1-w'*mass);
end
