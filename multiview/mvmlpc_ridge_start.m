function [F,r,W]=mvmlpc_ridge_start(X,Y,s,lambda)
%MVMLPC_RIDGE_START Embed a two-view additive ridge map exactly into a TT.
% Each input must have a final column of ones. X and Y are training only.
% The first channel carries the shared model. Other channels are initialized
% from the dominant residual directions. No core is masked during fitting.
[X,n,d]=mv_views(X);
Y=full(double(Y));l=size(Y,2);
if numel(X)~=2||any(d<2)||any(X{1}(:,end)~=1)||any(X{2}(:,end)~=1)||...
        n~=size(Y,1)||l<1||~isreal(Y)||~ismatrix(Y)||any(~isfinite(Y(:)))
    error('MVMLPC:ridge','Expected two views with a unit bias and aligned labels.');
end
validateattributes(s,{'numeric'},{'integer','scalar','>=',2,'<=',l+1});
validateattributes(lambda,{'numeric'},{'positive','finite','scalar','real'});
s=double(s);lambda=double(lambda);
D=[X{1}(:,1:end-1),X{2}];k=size(D,2);
if n<k
    W=full(D'*((full(D*D')+lambda*eye(n))\Y));
else
    W=(full(D'*D)+lambda*eye(k))\full(D'*Y);
end
% First view creates [I_l, x1 W1]. Second view creates [x2 W2; 1].
C1=zeros(d(1),l*(l+1));
C1(end,1:l*l)=reshape(eye(l),1,[]);
C1(1:end-1,l*l+(1:l))=W(1:d(1)-1,:);
C2=zeros(d(2),(l+1)*s);
C2(:,1:l)=W(d(1):end,:);C2(end,l+1)=1;
E=Y-D*W;
[U,~,~]=svd(E'*E);
V=U(:,1:s-1);
C2(end,l+2:end)=reshape([V;zeros(1,s-1)],1,[]);
B=[zeros(n,1),.1*(E*V);1,zeros(1,s-1)];
F={eye(l),C1,C2,B};r=[l,l+1,s];
end
