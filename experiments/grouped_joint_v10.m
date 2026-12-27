function [I,J,T,fold]=grouped_joint_v10(X,j)
%GROUPED_JOINT_V10 Five folds grouped by exact inputs, no label access.
% For Genbase the largest group has 149 examples, larger than 20% of X.
% Place larger groups first with deterministic ties by first row. The next
% fold is the validation sample. Preserve input order within partitions.
if ~ismatrix(X)||~isreal(X)||any(~isfinite(nonzeros(X)))||~isscalar(j)||~ismember(j,1:5)
    error('MLPC:fold','Expected finite real features and a fold index from 1 to 5.');
end
[~,~,ids]=unique(full(X),'rows');
count=accumarray(ids,1);
if numel(count)<5,error('MLPC:fold','Need at least five distinct inputs.');end
first=accumarray(ids,(1:numel(ids))',[],@min);
[~,order]=sortrows([-count first],[1 2]);
sizes=zeros(1,5);group=zeros(numel(count),1);
for k=reshape(order,1,[])
    [~,dest]=min(sizes);
    group(k)=dest;sizes(dest)=sizes(dest)+count(k);
end
fold=group(ids);
val=mod(j,5)+1;
I=find(fold~=j & fold~=val);J=find(fold==val);T=find(fold==j);
end
