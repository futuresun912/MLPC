function [G,L,b]=mv_scores(m,Z,ids,w)
% Separable reads for paired ablations. No test labels.
n=size(Z{1},1);B=m.F{end};
if strcmp(m.opt.part,'global')
    G=mv_forward(Z,m.F,m.shape,repmat(B(end,:),n,1));
    b=zeros(n,size(B,2));L=zeros(size(G));return
end
if nargin<3,b=mv_codes(m,Z);else,b=mv_codes(m,Z,ids,w);end
g=repmat(B(end,:),n,1);
if ~isfield(m,'codeMap') || (isfield(m.opt,'fastPress') && m.opt.fastPress)
    % Project each view once for both readouts. No gradient is needed, so
    % release the projection immediately and retain only the two suffixes.
    z=b;c=m.shape;
    for v=numel(Z):-1:1
        T=full(Z{v}*m.F{v+1});
        if c.cp
            g=T.*g;z=T.*z;
        else
            T=reshape(T,n,c.r(v),c.r(v+1));
            g=mv_right(T,g,c.o);z=mv_right(T,z,c.o);
        end
        clear T
    end
    G=g*m.F{1}';L=z*m.F{1}';
else
    G=mv_forward(Z,m.F,m.shape,g);
    L=mv_forward(Z,m.F,m.shape,b);
end
end
