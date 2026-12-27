function [p,h,fixed]=mlpc_residual_train(anchor,X,Y,Xval,Yval)
%MLPC_RESIDUAL_TRAIN Calibrate a sparse two-stage personal correction.
% The selected global estimator and its decision rule are held fixed.
% Validate three training-graph smoothness levels. A bounded validation
% slope limits local transfer. Keep the global fit if all corrections
% hurt validation. The third output is a separate fixed-strength diagnostic.
Yval=double(full(Yval));
G=mlpc_sparse_infer(anchor,Xval);
if ~isequal(size(Yval),size(G))||isempty(G)||any(Yval(:)~=0&Yval(:)~=1)
    error('MLPC:validation','Expected aligned binary validation labels.');
end
p=anchor;p.local_gain=0;p.smooth=0;
best=quality(p,G,Yval);
p.quality=best; h.choice=1;h.scores=zeros([size(G),4]);
h.scores(:,:,1)=G;h.log=zeros(4,3);h.log(1,:)=[0 0 best];h.fits=cell(1,3);
levels=[0 .5 1];
for j=1:numel(levels)
    [q,h.fits{j}]=mlpc_residual_fit(anchor,X,Y,levels(j));
    [~,~,parts]=mlpc_sparse_infer(q,Xval);
    L=parts.local;L(:,q.unseen)=0;
    if j==2
        fixed=set_gain(q,.15,levels(j));
        fixed.quality=quality(fixed,mlpc_sparse_infer(fixed,Xval),Yval);
    end
    E=Yval-G;
    beta=min(.2,max(0,sum(E(:).*L(:))/max(eps,2*sum(L(:).^2))));
    q=set_gain(q,beta,levels(j));
    S=mlpc_sparse_infer(q,Xval);
    val=quality(q,S,Yval);
    h.scores(:,:,j+1)=S;h.log(j+1,:)=[levels(j) beta val];
    % Prefer the first positive-gain model on an exact tie.
    if val>best+1e-12 || (abs(val-best)<=1e-12 && p.local_gain==0 && beta>0)
        p=q;best=val;p.quality=best;h.choice=j+1;
    end
end
end

function p=set_gain(p,beta,smooth)
p.model.B(1:end-1,:)=beta*p.model.B(1:end-1,:);
p.local_gain=beta;p.smooth=smooth;
end

function val=quality(p,S,Y)
z=mlpc_metrics(Y,S,mlpc_decide(S,p.rule));
a=z.auc_label;if ~isfinite(a),a=z.auc;end
val=(z.acc+z.macro+z.micro+z.auc+2*a)/6;
end
