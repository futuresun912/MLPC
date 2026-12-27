function [I,J,T]=v4_split(name,split,block,n)
%V4_SPLIT Read one fixed 60/20/20 permutation. v4 uses PCG64 61001:61005, v5 uses 73001:73005, v6 uses 88001:88005, v7 uses 103001:103005, v8 uses 117001:117005, v9 uses 136001:136005, v10 uses 153001:153005, v11 uses 170001:170005.
root=fileparts(fileparts(mfilename('fullpath')));
assert(ismember(name,{'birds','emotions','genbase','medical','yeast','rcv1s2'}));
assert(isscalar(split)&&ismember(split,1:5)&&ismember(block,{'main','extra','fresh','v4','v5','v6','v7','v8','v9','v10','v11'}));
folder=fullfile(root,'protocol');
if ~strcmp(block,'main'),folder=fullfile(folder,block);end
P=dlmread(fullfile(folder,[name '.csv']),',');
assert(isequal(sort(P,1),repmat((1:n)',1,5)));
a=round(.6*n);b=round(.8*n);
I=P(1:a,split);J=P(a+1:b,split);T=P(b+1:end,split);
end
