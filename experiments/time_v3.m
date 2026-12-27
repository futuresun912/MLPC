function time_v3(out,archives)
%TIME_V3 Paired V2 vs V3 runtime on the very same fitted V1 and V2 cores.
%   setup_mlpc; time_v3('rerun/v3')
%   time_v3('rerun/v3','results/v2') also checks V2 saved validation matrices.
%   Timings use test inference on prepared matrices and calibration on the
%   same validation scores, excluding refitting, data transforms and I/O.
%   Each method gets one warm-up and four alternating measurements.
%   Skip V1 Rcv1s2 due to the memory cost of dense training. V2 uses all six.
%   Frozen V2 reference functions are included below for reproducibility.
root=fileparts(fileparts(mfilename('fullpath')));
if nargin<1,out=fullfile(root,'results','v3');end
if ~exist(out,'dir'),mkdir(out);end
f=fopen(fullfile(out,'speed.csv'),'w');assert(f>=0);
cleanup=onCleanup(@()fclose(f)); %#ok<NASGU>
fprintf(f,['dataset,solver,split,trials,reference_predict_s,predict_s,reference_calibrate_s,' ...
    'calibrate_s,predict_ratio,calibrate_ratio,combined_ratio,max_score_error,max_weber_error,decision_changes\n']);
ds={'birds','emotions','genbase','medical','yeast','rcv1s2'};
for name=ds
    key=name{1};data=load(fullfile(root,'data',[key '.mat']),'X','Y');
    P=dlmread(fullfile(root,'protocol',[key '.csv']),',');
    a=round(.6*size(P,1));b=round(.8*size(P,1));
    I=P(1:a,1);V=P(a+1:b,1);T=P(b+1:end,1);
    for solver={'v1','v2'}
        if strcmp(solver{1},'v1')
            if strcmp(key,'rcv1s2'),continue;end
            p=refit_split(key,1,'linear');
            Sv=mlpc_infer(p,data.X(V,:));
            [Q,N]=mlpc_features(data.X(T,:),p.features);
            offset=0;
        else
            p=refit_sparse(key,1);
            Sv=mlpc_sparse_infer(p,data.X(V,:));
            [Q,N]=mlpc_features(data.X(T,:),p.features);
            if p.map==3,Q=mlpc_laplace(N,p.features.kernel);end
            [~,~,parts]=mlpc_sparse_infer(p,data.X(T,:));offset=parts.offset;
        end
        rng_before=rng;
        [S0,P0]=baseline_predict(p.model,Q,N);
        [S1,P1]=mlpc_predict(p.model,Q,N);
        err=max(abs(S0(:)-S1(:)));werr=max(abs(P0.Bquery(:)-P1.Bquery(:)));
        assert(err<1e-10 && werr<1e-10 && isequal(P0.indices,P1.indices) && isequal(P0.similarity,P1.similarity));
        X=data.Y(I,:);Y=data.Y(V,:);
        [r0,q0,m0]=baseline_calibrate(X,Sv,Y);
        [r1,q1,m1]=mlpc_calibrate(X,Sv,Y);
        assert(isequal(r0,r1) && isequal(r1,p.rule) && abs(q0-q1)<1e-12 && isequaln(m0,m1));
        changes=nnz(mlpc_decide(S0+offset,r0)~=mlpc_decide(S1+offset,r1));assert(changes==0);
        predict={@baseline_predict,@mlpc_predict};calibrate={@baseline_calibrate,@mlpc_calibrate};
        times=zeros(4,4);
        for j=1:4
            order=1:2;if mod(j,2),order=2:-1:1;end
            for k=order
                timer=tic;predict{k}(p.model,Q,N);times(j,k)=toc(timer);
                timer=tic;calibrate{k}(X,Sv,Y);times(j,k+2)=toc(timer);
            end
        end
        assert(isequal(rng_before,rng));
        t=median(times,1);
        fprintf(f,'%s,%s,1,4',key,solver{1});
        fprintf(f,',%.15g',[t t(1)/t(2) t(3)/t(4) sum(t([1 3]))/sum(t([2 4])) err werr changes]);
        fprintf(f,'\n');
        fprintf('%s %s predict %.2fx, calibrate %.2fx, max error %.3g.\n',key,solver{1},t(1)/t(2),t(3)/t(4),err);
        clear p Q N
    end
end
clear cleanup
if nargin>1 && ~isempty(archives),audit_candidates(root,ds,out,archives);end
end

function audit_candidates(root,ds,out,archives)
f=fopen(fullfile(out,'speed_candidates.csv'),'w');assert(f>=0);
cleanup=onCleanup(@()fclose(f)); %#ok<NASGU>
fprintf(f,'block,dataset,validation_candidates,rule_mismatches,metric_mismatches,max_quality_error\n');
for block={'main','extra','global','local','ridge','p12','p21','p11'}
    switch block{1}
        case 'main',folder=archives;keys=ds;
        case 'extra',folder=fullfile(archives,'extra');keys=ds;
        otherwise,folder=fullfile(archives,'predictions',block{1});keys=ds(1:3);
    end
    for name=keys
        key=name{1};data=load(fullfile(root,'data',[key '.mat']),'Y');
        count=0;rules=0;metrics=0;err=0;
        for split=1:5
            z=load(fullfile(folder,'predictions',sprintf('%s_%d_validation.mat',key,split)));
            train=data.Y(z.train,:);val=data.Y(z.val,:);
            for k=1:size(z.validation_scores,3)
                S=z.validation_scores(:,:,k);
                [a,b,c]=baseline_calibrate(train,S,val);
                [d,e,g]=mlpc_calibrate(train,S,val);
                count=count+1;rules=rules+~isequal(a,d);metrics=metrics+~isequaln(c,g);err=max(err,abs(b-e));
            end
        end
        fprintf(f,'%s,%s,%d,%d,%d,%.15g\n',block{1},key,count,rules,metrics,err);
        assert(rules==0 && metrics==0 && err<1e-12);
    end
end
end

% Frozen calibration and prediction kernels from V2. Shared decision and
% metric functions remain common to both sides of this comparison.
function [rule,value,metrics]=baseline_calibrate(Ytrain,S,Yval)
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

function [scores,parts]=baseline_predict(m,X,NX,k)
%MLPC_PREDICT Inductive scores via the k-neighbor Weber problem, Eq. 7.
% NX optional features for cosine search. They must match opt.neighbor_x.
% The local model geometry is Frobenius on L by D coefficients. Negative
% similarities are clipped to zero. No positive neighbors means global only.
if nargin<3||isempty(NX), NX=X; end
if nargin<4, k=5; end
X=double(X); NX=double(NX);
if size(X,2)~=m.d||size(NX,1)~=size(X,1)||size(NX,2)~=size(m.neighbors,2)||...
        k<1||k~=floor(k)||~isfinite(k)||any(~isfinite(nonzeros(X)))||any(~isfinite(nonzeros(NX)))
    error('MLPC:predict','Invalid query shape, neighborhood size or nonfinite features.');
end
n=size(X,1); r=size(m.A,2); s=size(m.B,2); k=min(m.n,k);
T=full(X*m.C);
common=mlpc_contract(T,repmat(m.B(end,:),n,1),r)*m.A';
ids=zeros(n,k); weights=zeros(n,k); med=zeros(n,s);
if ~strcmp(m.opt.mode,'global') && any(any(m.B(1:end-1,:)))
    search=normalize_rows(m.neighbors); query=normalize_rows(NX);
    for start=1:512:n
        I=start:min(start+511,n);
        sim=full(query(I,:)*search');
        for j=1:k
            [v,u]=max(sim,[],2);
            weights(I,j)=max(0,v); ids(I,j)=u;
            sim(sub2ind(size(sim),(1:numel(I))',u))=-inf;
        end
    end
    F=reshape(m.C,m.d*r,s);
    if issparse(m.C)
        % Blockwise Gram avoids an unsupported 3-D sparse reshape.
        G=zeros(s); AtA=m.A'*m.A;
        for j=1:s
            V=reshape(F(:,j),m.d,r)*AtA;
            G(:,j)=F'*V(:);
        end
    else
        R=reshape(permute(reshape(m.C,m.d,r,s),[1,3,2]),m.d*s,r);
        U=R*(m.A'*m.A);
        G=F'*reshape(permute(reshape(U,m.d,s,r),[1,3,2]),m.d*r,s);
    end
    med=weber(m.B,ids,weights,(G+G')/2);
end
individual=mlpc_contract(T,med,r)*m.A';
scores=common+individual;
if nargout>1
    parts=struct('globalScores',common,'local',individual,'Bquery',med,...
                 'indices',ids,'similarity',weights);
end
end

function A=normalize_rows(A)
A=spdiags(1./max(sqrt(full(sum(A.^2,2))),eps),0,size(A,1),size(A,1))*A;
end

function M=weber(B,ids,w,G)
% Weiszfeld with the subgradient correction at coincident sites.
[n,k]=size(ids); s=size(B,2);
P=reshape(B(ids(:),:),n,k,s);
w=bsxfun(@rdivide,w,max(sum(w,2),eps));
M=reshape(sum(bsxfun(@times,P,w),2),n,s);
for it=1:64
    E=reshape(bsxfun(@minus,P,reshape(M,n,1,s)),n*k,s);
    d=sqrt(max(0,reshape(sum((E*G).*E,2),n,k)));
    hit=d<=1e-12*max(1,sqrt(norm(G,'fro')));
    a=w./max(d,realmin); a(hit)=0;
    den=sum(a,2);
    cand=reshape(sum(bsxfun(@times,P,a),2),n,s);
    cand=bsxfun(@rdivide,cand,max(den,eps));
    diff=cand-M;
    g=den.*sqrt(max(0,sum((diff*G).*diff,2)));
    fraction=max(0,1-sum(w.*hit,2)./max(g,eps)); fraction(den==0)=0;
    step=bsxfun(@times,diff,fraction); M=M+step;
    if max(abs(step(:)))<=1e-8*max(1,max(abs(M(:)))), break; end
end
end
