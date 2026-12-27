function p=mlpc_snapshot(p,fixedWeber)
%MLPC_SNAPSHOT Cache geometry shared by V5 and V6 prediction handles.
assert(islogical(fixedWeber)&&isscalar(fixedWeber));
p.model.fixedWeber=fixedWeber;
m=p.model;
if ~strcmp(m.opt.mode,'global') && any(any(m.B(1:end-1,:)))
    [centers,gram]=mlpc_weber_geometry(m);
    p.model.weberCache=struct('centers',centers,'gram',gram);
end
if issparse(m.C) && strcmp(p.recipe,'sparse')
    % Access feature columns directly for short queries. For longer batches
    % pack each channel on occupied rows if that costs <= 64 MiB.
    plan.transposed=m.C';
    r=size(m.A,2);s=size(m.B,2);rows=cell(1,s);
    for j=1:s
        rows{j}=find(any(m.C(:,(j-1)*r+(1:r)),2));
    end
    if r*sum(cellfun(@numel,rows))<=8*1024^2
        plan.rows=rows;
        for j=1:s
            plan.coef{j}=full(m.C(rows{j},(j-1)*r+(1:r)));
        end
    end
    p.model.contraction=plan;
    p.model.C=[]; % The stored transpose contains all entries.
end
end
