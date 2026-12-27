function run_joint_v11(out,names,blocks,splits)
%RUN_JOINT_V11 Five matched controls of complementary local transfer.
% setup_mlpc; run_joint_v11(); then audit_joint_v11.py --directory rerun/v11
% By default include the separate Genbase duplicate-disjoint diagnostic.
if nargin<1,out=fullfile('rerun','v11');end
if nargin<2,names={'birds','emotions','genbase'};end
if nargin<3,blocks={'v11','v10','grouped'};end
if nargin<4,splits=1:5;end
if ischar(names),names={names};end
if ischar(blocks),blocks={blocks};end
folder=fullfile(out,'joint');if ~exist(folder,'dir'),mkdir(folder);end
root=fileparts(fileparts(mfilename('fullpath')));
for nm=names
    name=nm{1};d=load(fullfile(root,'data',[name '.mat']),'X','Y');
    for b=blocks
        block=b{1};grouped=strcmp(block,'grouped');
        if grouped&&~strcmp(name,'genbase'),continue;end
        for j=splits
            if grouped
                [I,J,T]=grouped_joint_v10(d.X,j);
            else
                [I,J,T]=v4_split(name,j,block,size(d.X,1));
            end
            X=d.X(I,:);Y=d.Y(I,:);Q=d.X(J,:);V=d.Y(J,:);R=d.X(T,:);
            seed=16+j;
            ticCPU=cputime;[p,h]=mlpc_joint_v11(X,Y,Q,V,seed);
            trainCPU=cputime-ticCPU;
            ticCPU=cputime;[S,H,q]=mlpc_joint_v11_infer(p,R);
            testCPU=cputime-ticCPU;
            [A,B,C]=mlpc_joint_v11_cores(p);
            [occ,widths,within]=counts({A,B,C});
            [baseOcc,baseWidths,baseWithin]=counts({p.model.A,p.model.B,p.model.C});
            assert(isequal(p.model.B(end,2:end),zeros(1,9)));
            assert(all(diff(h.objective)<=1e-9));
            assert(norm(h.common-h.parts.common,'fro')<1e-9);
            gain=p.anchor.gain;beta=p.anchor.beta;codes=p.anchor.codes;rule=p.rule;
            val=h.parts;validation=h.scores;globalRule=h.globalRule;anchorRule=h.anchorRule;
            objective=h.objective;
            controls=struct();
            for mode={'local','joint'}
                arm=mode{1};
                ticCPU=cputime;[m,l]=mlpc_joint_v10(X,Y,Q,V,arm,seed);
                z.trainCPU=cputime-ticCPU;
                ticCPU=cputime;z.S=mlpc_joint_v10_infer(m,R);
                z.testCPU=cputime-ticCPU;
                z.validation=l.scores;z.rule=m.rule;
                [z.occ,z.widths,z.within]=counts({m.model.A,m.model.B,m.model.C});
                controls.(arm)=z;
            end
            file=fullfile(folder,sprintf('%s_%s_%d.mat',name,block,j));
            save(file,'I','J','T','seed','gain','beta','codes','rule','val','q','S','H','validation',...
                'globalRule','anchorRule','objective','occ','widths','within','baseOcc','baseWidths',...
                'baseWithin','trainCPU','testCPU','controls','-v7');
            fprintf('%s %s %d joint training %.4g, inference %.4g\n',name,block,j,trainCPU,testCPU);
        end
    end
end
end

function [occ,widths,within]=counts(cores)
occ=cellfun(@(x)full(sum(x~=0,2)),cores,'UniformOutput',false);
widths=cellfun(@(x)size(x,2),cores);
within=1-cellfun(@sum,occ)./max(1,widths.*cellfun(@nnz,occ));
assert(all(within>=[.75 2/3 .75]-1e-12));
end
