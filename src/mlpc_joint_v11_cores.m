function [A,B,C]=mlpc_joint_v11_cores(p)
%MLPC_JOINT_V11_CORES Exact packed TT before the shared cold-label rule.
% Apply Z from mlpc_joint_v10_map. At inference interpolate training B
% rows by the local softmax and add the last row. Disclose the identity
% label core and structural zeros separately from learned sparsity.
m=p.model;a=p.anchor;r=m.labels;s=a.channels;
A=eye(r);B=sparse(m.n+1,s);
B(end,1)=1-a.gain;B(1:m.n,2:r+1)=a.gain*a.codes;
if p.features.text,bias=.1;else,bias=.25;end
C=sparse(m.d,r*s);
C(:,1:r)=m.C(:,1:r)*m.B(end,1)*m.A';
C(end,r+(1:r+1:r*r))=1/bias;
end
