function test_mlpc()
%TEST_MLPC Offline unit tests for single-view MLPC and optional MVMLPC.
% From the project root, run test_mlpc. No real data or toolboxes required.
old=rng; cleanup=onCleanup(@()rng(old)); %#ok<NASGU>
rng(930,'twister');
test_contract();
test_penalties();
test_optimization();
test_weber();
test_metrics();
test_thresholds();
test_preprocess();
test_splits();
test_pipeline();
fprintf('PASS MLPC: TT, penalties, training, Weber, metrics, calibration, features, splits.\n');
folder=fullfile(fileparts(fileparts(mfilename('fullpath'))),'multiview');
if exist(fullfile(folder,'test_mvmlpc.m'),'file')==2
    previous=path; restore=onCleanup(@()path(previous)); %#ok<NASGU>
    addpath(folder);
    before=rng;
    test_mvmlpc();
    assert(isequal(before,rng),'Multiview test changed the caller RNG.');
end
end

function test_contract()
for dims={[9 4 5 3 2],[1 3 2 1 4],[6 1 2 2 1],[1 1 1 1 1]}
    z=dims{1}; n=z(1); d=z(2); l=z(3); r=z(4); s=z(5);
    m=struct('A',randn(l,r),'B',randn(n+1,s),'C',randn(d,r*s));
    X=randn(n,d);
    D=bsxfun(@plus,m.B(1:n,:),m.B(end,:));
    dense=explicit_train(m,X);
    close_to(mlpc_contract(X*m.C,D,r)*m.A',dense);
    close_to(mlpc_contract(full(sparse(X)*m.C),D,r)*m.A',dense);
end
end

function test_penalties()
V=[-4 1 0 1;2 2 -2 -2;0 -.01 4 .2;0 0 0 0];
Z=[2 0 0 -3;0 0 0 0;-.7 .02 1 1;1 1 1 1];
a=[.02;.3;3;2];
o=struct('p',2,'q',2,'penalty','exclusive');
for rate={a,.375}
    t=rate{1}; U=mlpc_prox(V,Z,t,o);
    % Exact first-order conditions for the squared-l1 proximal operator.
    threshold=repmat(2*t.*sum(abs(U),2),1,size(U,2));
    mask=U~=0;
    close_to(V(mask)-U(mask),threshold(mask).*sign(U(mask)));
    assert(all(abs(V(~mask))<=threshold(~mask)+1e-12));
end
close_to(mlpc_prox(V,Z,0,o),V);
o.penalty='ridge';
close_to(mlpc_prox(V,Z,a,o),bsxfun(@rdivide,V,1+2*a));
o.penalty='exclusive';
for p=[1,2]
    for q=[1,2]
        o.p=p; o.q=q;
        m=struct('opt',o,'A',Z,'B',Z','C',[Z,V]);
        [theta,raw,reg]=mlpc_selectors(m);
        for key={'A','B','C'}
            f=key{1}; T=theta.(f); R=raw.(f); both=reg.(f);
            assert(all(T(:)>=0) && all(isfinite(R(:))));
            close_to(sum(T.^q,2),ones(size(T,1),1));
            close_to(R.*T,m.(f));
            close_to(both,[sum(abs(R(:)).^p),sum(abs(R(:)).^p)]);
            % The optimized selector cannot cost more than uniform weights.
            alt=m.(f)*size(m.(f),2)^(1/q);
            assert(both(1)<=sum(abs(alt(:)).^p)+1e-9);
        end
        if p==2 && q==2, continue; end
        % Nonconvex cases use the fixed-selector majorizer, not its exact prox.
        T=theta.A; U=mlpc_prox(V,Z,a,o);
        for j=1:numel(U)
            [row,~]=ind2sub(size(U),j);
            if T(j)==0
                assert(U(j)==0);
            elseif p==1
                close_to(U(j),sign(V(j))*max(0,abs(V(j))-a(row)/T(j)));
            else
                close_to(U(j),V(j)/(1+2*a(row)/T(j)^2));
            end
        end
    end
end
end

function test_optimization()
X=randn(22,7); Y=double(rand(22,4)>.55);
for mode={'joint','global','local'}
    for pair={[2,2],[1,2],[2,1],[1,1],[0,0]}
        v=pair{1}; o=struct('r1',3,'r2',3,'max_iter',14,'tol',1e-9,...
            'lambda1',.004,'lambda2',.013,'mode',mode{1},'seed',19);
        if v(1)==0, o.penalty='ridge'; else, o.p=v(1); o.q=v(2); end
        before=rng;
        [m,h]=mlpc_fit(sparse(X),Y,o);
        assert(isequal(before,rng),'mlpc_fit changed the caller RNG.');
        obj=h.objective;
        assert(all(isfinite(obj)) && numel(obj)==h.n_iter+1);
        assert(obj(end)<obj(1) && all(diff(obj)<=1e-10*max(1,obj(1))));
        true_loss=norm(explicit_train(m,X)-Y,'fro')^2;
        close_to(h.loss,true_loss);
        if v(1)==0
            pa=sum(m.A(:).^2); pb=sum(m.B(:).^2); pc=sum(m.C(:).^2);
        else
            [~,~,reg]=mlpc_selectors(m);
            pa=reg.A(1); pb=reg.B(1); pc=reg.C(1);
        end
        close_to(h.regularizers,[o.lambda2*pa,o.lambda2*pb,o.lambda1*pc]);
        close_to(obj(end),true_loss+sum(h.regularizers));
        [S,P]=mlpc_predict(m,X(1:4,:));
        close_to(S,P.local+P.globalScores);
        if strcmp(o.mode,'local')
            assert(~any(m.B(end,:)) && ~any(P.globalScores(:)));
        elseif strcmp(o.mode,'global')
            assert(~any(any(m.B(1:end-1,:))) && ~any(P.local(:)));
        end
    end
end
% Underdetermined ridge initialization, single output and rank-one factors.
o=struct('r1',1,'r2',1,'max_iter',4,'tol',0);
[m,h]=mlpc_fit(sparse(X'),Y(1:7,1),o);
o.initial=m;
[~,again]=mlpc_fit(X',Y(1:7,1),o);
close_to(again.objective(1),h.objective(end));
o=struct('init','random','r1',2,'r2',3,'seed',937,'max_iter',4);
before=rng;
m=mlpc_fit(X,Y,o); again=mlpc_fit(X,Y,o);
assert(isequal(before,rng));
close_to(m.A,again.A); close_to(m.B,again.B); close_to(m.C,again.C);
must_reject(@()mlpc_fit(X,Y(2:end,:),o));
must_reject(@()mlpc_fit(X,Y,struct('r1',5)));
must_reject(@()mlpc_fit(X,Y,struct('neighbor_x',nan(22,3))));
assert(isequal(before,rng),'Error path changed the caller RNG.');
end

function test_weber()
% Unequal lengths and an anisotropic A distinguish Frobenius distance on W
% from both distance on B and a simple weighted mean.
angles=(0:4)'*2*pi/5;
B=bsxfun(@times,[cos(angles),sin(angles)/3],[1.2;1;.85;1.4;1]);
w=[1;.85;.97;.88;.92];
m=struct('A',[1 .2;-.1 3;.3 0],'C',[1 0 .1 0;0 .1 0 1;-.1 0 .1 .1],...
    'B',[B;.2 -.3],'n',5,'d',3,'neighbors',[w,sqrt(1-w.^2)],...
    'opt',struct('mode','joint'));
x=[2 -1 .5]; q=[1 0];
[S,P]=mlpc_predict(m,x,q,1);
assert(P.indices==1); close_to(P.Bquery,B(1,:));
close_to(S,x*coefficients(m,B(1,:)+m.B(end,:))');
[S,P]=mlpc_predict(m,x,q,7);
[sorted,order]=sort(w,'descend');
close_to(P.indices,order'); close_to(P.similarity,sorted');
sites=zeros(5,9);
for i=1:5
    W=coefficients(m,B(i,:));
    sites(i,:)=W(:)';
end
% Independent Weiszfeld calculation in the full L*D dimensional space.
point=w'*sites/sum(w);
for t=1:500
    distances=sqrt(sum(bsxfun(@minus,sites,point).^2,2));
    assert(min(distances)>1e-6);
    weights=w./distances; next=weights'*sites/sum(weights);
    if norm(next-point)<1e-13, break; end
    point=next;
end
close_to(coefficients(m,P.Bquery),reshape(point,3,3),1e-6);
close_to(S,x*(reshape(point,3,3)+coefficients(m,m.B(end,:)))',1e-6);
% No positive similarities and a zero query both fall back to the global core.
[S,P]=mlpc_predict(m,repmat(x,2,1),[-1 0;0 0],5);
close_to(P.local,zeros(2,3)); close_to(S,P.globalScores);
% In one dimension with equal weights, a repeated site is the exact median.
m.A=1; m.C=1; m.d=1; m.B=[1;2;2;4;6;9]; m.neighbors=ones(5,1);
[S,P]=mlpc_predict(m,2,1,5);
close_to(P.Bquery,2,1e-6); close_to(S,22,1e-6);
must_reject(@()mlpc_predict(m,2,1,0));
end

function test_metrics()
Y=[1 0 0 0;1 1 0 0;0 0 0 0;1 1 1 1;0 1 0 1];
S=[1 1 .9 .9;3 0 0 1;.1 .1 .1 .1;.7 .6 .6 .7;.2 .2 .4 .2];
H=double(S>=.5); z=mlpc_metrics(Y,S);
[e,v]=pairwise_auc(Y,S); [a,u]=pairwise_auc(Y',S');
close_to(z.auc,mean(e)); close_to(z.auc_example_valid,mean(e(v)));
close_to(z.auc_label,mean(a(u)));
assert(z.valid_examples==3 && z.valid_labels==4);
% All-zero true AND predicted sets contribute zero to the Jaccard mean.
close_to(z.acc,(1/4+1/3+0+1+0)/5);
close_to(z.micro,2*sum(sum(H.*Y))/(sum(H(:))+sum(Y(:))));
close_to(z.macro,mean(2*sum(H.*Y,1)./sum(H+Y,1)));
close_to(z.exact,2/5);
z=mlpc_metrics(zeros(3,4),zeros(3,4));
assert(z.acc==0 && z.micro==0 && z.macro==0 && z.auc==0);
assert(z.exact==1 && z.valid_examples==0 && z.valid_labels==0);
assert(isnan(z.auc_label) && isnan(z.auc_example_valid));
z=mlpc_metrics([1 0;0 0],[.2 .2;.1 .3]);
assert(z.valid_labels==1 && z.valid_examples==1);
close_to(z.auc_label,1); close_to(z.auc_example_valid,.5); close_to(z.auc,.25);
z=mlpc_metrics([1;0;0],[.5;.4;.5]);
close_to(z.auc_label,.75); assert(isnan(z.auc_example_valid));
z=mlpc_metrics([1 0 0],[.5 .4 .5]);
close_to(z.auc,.75); assert(isnan(z.auc_label));
must_reject(@()mlpc_metrics(Y,S+NaN,H));
must_reject(@()mlpc_metrics(2*Y,S,H));
end

function test_thresholds()
train=[1 0 0;0 1 0;0 1 0;1 1 1];
S=[.03 .04 .02;.17 .41 .13;.66 .60 .34;.05 .12 .31];
val=[0 1 0;0 1 0;1 1 0;0 0 1];
original=S;
[rule,quality,m]=mlpc_calibrate(train,S,val);
assert(rule.atleastone && isequal(S,original));
H=mlpc_decide(S,rule);
assert(all(any(H,2)) && isequal(H(1,:),logical([0 1 0])));
close_to(quality,mean([m.acc,m.auc,m.macro,m.micro]));
prior=mean(train,1)+.01; prior=prior/mean(prior);
close_to(rule.threshold,rule.base*prior.^rule.alpha);
% Recompute the validation optimum directly with the public metric function.
best=-inf;
for alpha=[0 .2 .4]
    for base=[.05:.025:.50,.55:.05:.65]
        r=struct('threshold',round(1000*base)/1000*prior.^alpha,'atleastone',true);
        z=mlpc_metrics(val,S,mlpc_decide(S,r));
        best=max(best,mean([z.acc,z.auc,z.macro,z.micro]));
    end
end
close_to(best,quality);
rule=mlpc_calibrate([train;0 0 0],S,val);
assert(~rule.atleastone && ~any(mlpc_decide(zeros(1,3),rule)));
assert(all(mlpc_decide(rule.threshold,rule)));
must_reject(@()mlpc_calibrate(train(:,1:2),S,val));
end

function test_preprocess()
X=[1 2 0;2 4 0;3 7 0;4 6 0]; Q=[5 2 900;1 1 0];
o=struct('text',false,'bias',1,'transform',1);
[Z,NX,state]=mlpc_features(X,o);
close_to(state.keep(:),[1;2]); close_to(state.mean,mean(X(:,1:2),1));
close_to(std(NX,0,1),[1 1]); close_to(Z,[NX,ones(4,1)]);
[q,n,s]=mlpc_features(Q,state);
assert(isequal(s,state));
close_to(n,bsxfun(@rdivide,bsxfun(@minus,Q(:,1:2),state.mean),state.scale));
close_to(q,[n,ones(2,1)]);
o.transform=2;
[Z,NX,state]=mlpc_features(X,o);
close_to(state.centers,NX);
[q,n,s]=mlpc_features(Q,state); assert(isequal(s,state));
K=zeros(2,4);
for i=1:2
    for j=1:4, K(i,j)=exp(-sum((n(i,:)-NX(j,:)).^2)/state.width); end
end
close_to(q,[K/state.chol,ones(2,1)]);
assert(size(Z,2)==5);
o=struct('text',true,'transform',2,'bias',0,'selected',[2 1]);
[z,n,state]=mlpc_features(sparse([9 16 0;0 0 0;1 1 2]),o);
close_to(full(n(1:2,:)),[.6 .8 0;0 0 0]); close_to(z,n(:,[2 1]));
[z,n,s]=mlpc_features(sparse([4 16 16]),state);
assert(isequal(s,state)); close_to(full(n),[1 2 2]/3); close_to(z,n(:,[2 1]));
end

function test_splits()
before=rng; split=mlpc_split(101,17);
assert(isequal(before,rng) && isequal(split,mlpc_split(101,17)));
ids=[split.train(:);split.val(:);split.test(:)];
assert(isequal(sort(ids),(1:101)') && numel(split.train)==61 && numel(split.val)==20);
end

function Y=explicit_train(m,X)
Y=zeros(size(X,1),size(m.A,1));
for i=1:size(X,1)
    W=coefficients(m,m.B(i,:))+coefficients(m,m.B(end,:));
    Y(i,:)=X(i,:)*W';
end
end

function W=coefficients(m,b)
W=zeros(size(m.A,1),size(m.C,1));
for j=1:size(m.C,1)
    slice=reshape(m.C(j,:),size(m.A,2),numel(b));
    W(:,j)=m.A*slice*b';
end
end

function [a,v]=pairwise_auc(Y,S)
a=zeros(size(Y,1),1); v=any(Y,2)&any(~Y,2);
for i=find(v)'
    delta=bsxfun(@minus,S(i,Y(i,:)==1)',S(i,Y(i,:)==0));
    a(i)=mean((delta(:)>0)+.5*(delta(:)==0));
end
end

function close_to(x,y,tol)
if nargin<3, tol=1e-9; end
assert(isequal(size(x),size(y)),'Mismatched dimensions.');
assert(norm(x(:)-y(:))<=tol*max(1,norm(y(:))),'Numerical check failed.');
end

function must_reject(f)
caught=false;
try
    f();
catch
    caught=true;
end
assert(caught,'Expected invalid input to raise an error.');
end

function test_pipeline()
X=randn(45,8); Y=double(randn(45,3)>.3);
opt=struct('max_iter',6,'seed',29,'r2',4);
[p,h]=mlpc_train(X(1:30,:),Y(1:30,:),X(31:40,:),Y(31:40,:),opt);
[q,h2]=mlpc_train(X(1:30,:),Y(1:30,:),X(31:40,:)*3,1-Y(31:40,:),opt);
close_to(p.model.C,q.model.C); close_to(h.objective,h2.objective);
[S,H,P]=mlpc_infer(p,X(41:end,:)); close_to(S,P.globalScores+P.local);
assert(isequal(H,mlpc_decide(S,p.rule)));
must_reject(@()mlpc_infer(p,X(:,1:3)));
m=mlpc_fit(sparse([1;2;3]),[0;1;0],struct('r1',1,'r2',1,'max_iter',3));
assert(all(isfinite(mlpc_predict(m,sparse([0;1])))));
end
