function idx=mlpc_split(n,seed)
% Preserve the caller's RNG. Split sampling is independent of model fitting.
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
rng(seed,'twister'); v=randperm(n); a=round(n*.6); b=round(n*.8);
idx=struct('train',v(1:a),'val',v(a+1:b),'test',v(b+1:end));
end
