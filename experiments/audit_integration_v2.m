function report=audit_integration_v2(out,reference)
%AUDIT_INTEGRATION_V2 Check model choices and compare paired test results.
%   a=audit_integration_v2();
%   a=audit_integration_v2('results/v2','results/main');
% The optional second argument checks the joint track against a linear
% benchmark run from the same numerical environment, including all 90
% validation scores. The audit uses no results to tune any models.
% Positive deltas favor joint. SD measures the variation of the five
% paired differences. Splits can overlap, so no independence is assumed.

root=fileparts(fileparts(mfilename('fullpath')));
if nargin<1 || isempty(out), out=fullfile(root,'results','v2'); end
if nargin<2, reference=''; end
datasets={'birds','emotions','genbase'};
variants={'joint','global','local','ridge'};
metrics={'acc','auc','macro','micro','auc_label'};
data=read_rows(fullfile(out,'integration.csv'));
assert(numel(data.split)==60);
scores=zeros(5,5,3,4); % split, metric, dataset, variant
residual=0;
for d=1:3
    for s=1:5
        for v=1:4
            hit=strcmp(data.dataset,datasets{d}) & strcmp(data.variant,variants{v}) ...
                & str2double(data.split)==s;
            assert(nnz(hit)==1,'Expected one record per dataset, split and variant.');
            r=find(hit);
            values=zeros(1,6);
            for k=1:6
                col=data.(sprintf('val_score_%d',k));
                values(k)=str2double(col{r});
            end
            [best,first]=max(values);
            assert(all(isfinite(values)) && first==str2double(data.candidate{r}));
            assert(abs(best-str2double(data.val_score{r}))<1e-12);
            assert(str2double(data.seed{r})==16+s && str2double(data.limit{r})==100);
            assert(str2double(data.iterations{r})<=100);
            assert(str2double(data.objective_final{r})<=str2double(data.objective_initial{r}));
            assert(str2double(data.max_increase{r})<=1e-8);
            if v<4
                assert(strcmp(data.mode{r},variants{v}) && strcmp(data.penalty{r},'exclusive'));
            else
                assert(strcmp(data.mode{r},'joint') && strcmp(data.penalty{r},'ridge'));
            end
            for k=1:numel(metrics)
                col=data.(metrics{k});
                scores(s,k,d,v)=str2double(col{r});
            end
            if v==1 && ~isempty(reference)
                tag=sprintf('%s_%d',datasets{d},s);
                prev=read_rows(fullfile(reference,[tag '.csv']));
                row=find(strcmp(prev.track,'linear'));
                assert(isscalar(row));
                validation=dlmread(fullfile(reference,[tag '_validation.csv']),',');
                assert(isequal(validation(1:6,1),(1:6)') && all(validation(1:6,2)==1));
                assert(all(isfinite(validation(1:6,14))));
                residual=max(residual,max(abs(values-validation(1:6,14)')));
                for field=[metrics,{'candidate','base','exponent','val_score','auc_example_valid'}]
                    old=prev.(field{1}); new=data.(field{1});
                    gap=abs(str2double(old{row})-str2double(new{r}));
                    assert(isfinite(gap));
                    residual=max(residual,gap);
                end
            end
        end
    end
end
assert(all(isfinite(scores(:))) && all(scores(:)>=0 & scores(:)<=1));
if ~isempty(reference)
    assert(residual<1e-10,'Joint results differ from the supplied linear reference.');
    fprintf('Joint reference matched. Maximum absolute difference %.3g.\n',residual);
end
report.datasets=datasets;
report.variants=variants;
report.metrics=metrics;
report.scores=scores;
report.means=reshape(mean(scores,1),5,3,4); % metric, dataset, variant
fprintf('Joint minus each independently tuned control. Rows are Birds, Emotions and Genbase.\n');
fprintf('Columns are ACC, example AUC, Macro F1 and Micro F1.\n');
for v=2:4
    diffPair=scores(:,1:4,:,1)-scores(:,1:4,:,v);
    gap=reshape(mean(diffPair,1),4,3)';
    pairedSD=reshape(std(diffPair,0,1),4,3)';
    votes=[nnz(gap>1e-12),nnz(abs(gap)<=1e-12),nnz(gap < -1e-12)];
    report.(variants{v})=struct('delta',gap,'pairedSD',pairedSD,'winsTiesLosses',votes, ...
        'splitWins',reshape(sum(diffPair>1e-12,1),4,3)');
    fprintf('Against %s, wins %d, ties %d, losses %d.\n',variants{v},votes);
    fprintf('%+.7f %+.7f %+.7f %+.7f\n',gap');
end
report.winsAgainstBoth=nnz(report.('global').delta>1e-12 & report.local.delta>1e-12);
fprintf('Joint exceeds both single-component means in %d of 12 cells.\n',report.winsAgainstBoth);
end

function rows=read_rows(file)
% Numeric records and simple identifiers written by the experiment scripts.
fid=fopen(file,'rt');
if fid<0, error('MLPC:audit','Cannot read %s.',file); end
cleanup=onCleanup(@() fclose(fid)); %#ok<NASGU>
names=strsplit(strtrim(fgetl(fid)),',');
columns=textscan(fid,repmat('%s',1,numel(names)),'Delimiter',',','ReturnOnError',false);
for k=1:numel(names), rows.(names{k})=columns{k}; end
end
