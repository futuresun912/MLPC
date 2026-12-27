function run_personal_v8(out,names,blocks,splits)
%RUN_PERSONAL_V8 Matched linear ESTF diagnostic with training-time transfer.
% All selections, caps, seeds, k and permutations are as in run_personal_v7.
% The mixing weight was fixed on historical training/validation data.
% Python aggregates the raw CSVs and pairs them with published V7 controls.
if nargin<1,out=fullfile('rerun','v8');end
if nargin<2,names={'birds','emotions','genbase','medical','yeast','rcv1s2'};end
if nargin<3,blocks={'v7','v8'};end
if nargin<4,splits=1:5;end
if ischar(blocks),blocks={blocks};end
for key=reshape(blocks,1,[])
    block=key{1}; assert(ismember(block,{'v7','v8'}));
    run_personal_v7(fullfile(out,'personal',block),names,splits,block,.35);
end
end
