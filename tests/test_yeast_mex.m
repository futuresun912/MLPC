function test_yeast_mex()
%TEST_YEAST_MEX Compare optional MEX to feature-order MATLAB sums.
root=fileparts(fileparts(mfilename('fullpath')));
target=fullfile(root,'rerun','mex',['mlpc_yeast_l1_mex.' mexext]);
if exist('mlpc_yeast_l1_mex','file')~=3 || ~strcmp(which('mlpc_yeast_l1_mex'),target)
    fprintf('SKIP Yeast L1 MEX is optional and is disabled.\n');
    return
end
old=rng;restore=onCleanup(@()rng(old)); %#ok<NASGU>
rng(271,'twister');
A=randn(301,79);B=randn(251,79);
A(1,:)=0;A(129,:)=A(128,:);B(3,:)=A(7,:);
assert(isequal(mlpc_yeast_l1_mex(A),reference(A,A)));
assert(isequal(mlpc_yeast_l1_mex(A,B),reference(A,B)));
assert(isequal(mlpc_yeast_l1_mex(B(1,:),A),reference(B(1,:),A)));
assert(isequal(mlpc_yeast_l1_mex(zeros(0,79),A),zeros(0,301)));
assert(isequal(mlpc_yeast_l1_mex(zeros(2,0),zeros(4,0)),zeros(2,4)));
invalid={single(B),B(:,1:78),sparse(B),complex(B,B),zeros(2,4,3)};
for i=1:numel(invalid)
    rejected=false;
    try
        result=mlpc_yeast_l1_mex(A,invalid{i}); %#ok<NASGU>
    catch err
        rejected=strcmp(err.identifier,'MLPC:yeastL1');
    end
    assert(rejected);
end
fprintf('PASS Yeast L1 MEX exact training, query and input checks.\n');
end

function D=reference(A,B)
D=zeros(size(A,1),size(B,1));
for j=1:size(A,2)
    D=D+abs(A(:,j)-B(:,j)');
end
end
