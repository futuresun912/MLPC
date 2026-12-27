function run_penalty_v10(out,blocks,names,splits)
%RUN_PENALTY_V10 Five unmasked, matched-cost fits on Table IV datasets.
% setup_mlpc; run_penalty_v10(); then python tools/audit_penalty_v10.py --directory rerun/v10
if nargin<1,out=fullfile('rerun','v10');end
if nargin<2,blocks={'v10','v9'};end
if nargin<3,names={'birds','emotions','genbase'};end
if nargin<4,splits=1:5;end
if ischar(names),names={names};end
if ischar(blocks),blocks={blocks};end
folder=fullfile(out,'penalty');
if ~exist(folder,'dir'),mkdir(folder);end
root=fileparts(fileparts(mfilename('fullpath')));
for bk=reshape(blocks,1,[])
    block=bk{1};
    for key=reshape(names,1,[])
        name=key{1};assert(ismember(name,{'birds','emotions','genbase'}));
        d=load(fullfile(root,'data',[name '.mat']),'X','Y');
        for j=reshape(splits,1,[])
            [I,J,T]=v4_split(name,j,block,size(d.X,1));
            seed=16+j;
            for lab={'p22','p21','p12','p11','ridge'}
                arm=lab{1};
                t=cputime;
                [p,h,lean,anchor]=mlpc_penalty_v10(d.X(I,:),d.Y(I,:),d.X(J,:),d.Y(J,:),arm,seed);
                elapsed=cputime-t;
                ix=[p.index lean.index anchor.index];
                widths=[size(p.model.A,2),size(p.model.B,2),size(p.model.C,2)];
                initial=arrayfun(@(z)z.objective(1),h);
                if strcmp(arm,'p22')
                    reference=initial;weights=h(1).reference;
                else
                    assert(all(abs(initial-reference)<1e-8*max(1,reference)));
                    assert(all(abs(weights-h(1).reference)<1e-8*max(1,weights)));
                end
                % No test labels. The three frozen rules reuse a single
                % prediction when two or three indices coincide.
                [S,H]=mlpc_infer(p,d.X(T,:));
                if ix(2)~=ix(1)
                    [S(:,:,2),H(:,:,2)]=mlpc_infer(lean,d.X(T,:));
                else
                    S(:,:,2)=S(:,:,1);H(:,:,2)=H(:,:,1);
                end
                k=find(ix(1:2)==ix(3),1);
                if isempty(k)
                    [S(:,:,3),H(:,:,3)]=mlpc_infer(anchor,d.X(T,:));
                else
                    S(:,:,3)=S(:,:,k);H(:,:,3)=H(:,:,k);
                end
                file=fullfile(folder,sprintf('%s_%s_%d_%s.mat',name,block,j,arm));
                save([file '.tmp'],'I','J','T','arm','seed','widths','ix','h','S','H','elapsed','-v7');
                movefile([file '.tmp'],file,'f');
                fprintf('%s %s %d %s [%.3f s]\n',block,name,j,arm,elapsed);
                clear p lean anchor h S H
            end
        end
    end
end
end
