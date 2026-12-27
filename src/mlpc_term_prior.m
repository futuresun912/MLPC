function P=mlpc_term_prior(vocabulary,codes)
%MLPC_TERM_PRIOR Optional lexical prior for the MULAN Medical benchmark.
% P=mlpc_term_prior() returns a 1449-by-45 binary sparse matrix in the
% original medical.arff attribute order. P(i,j)=1 links token i to label j.
% Supply vocabulary as a cell array of token names for a different ordering.
% Optional codes can be e.g. '593_70' or 'Class-0-593_70' in a cell array.
% Out-of-vocabulary terms and unrecognized codes give zero prior weight.
%
% This hand-written association table uses ARFF token names and knowledge
% of the code meanings. It is extra supervision outside the paper's method.
% The same table applies across all folds. It uses no example data.
% Source schema: https://mulan.sourceforge.net/datasets-mlc.html
% Code references: https://www.cms.gov/Medicare/Coding/ICD9ProviderDiagnosticCodes/codes
%
% For a residual model on normalized features X, use target Y-gamma*X*P.
% At inference add gamma*Q*P to its raw scores on queries Q, with the same
% normalization. Apply the prior before restricting the learned design to
% training-active columns, so novel words still contribute. Exclude bias.
%
% Each line gives the label suffix, original feature indices (one-based),
% and those same tokens in the corresponding order.
tableData={
    '593_70', [1073 1074 1390 1391], 'reflux reflux; vesicoureteral vesicoureteric';
    '079_99', [1396], 'viral';
    '786_09', [267 268 763 1107 1112 1276], 'breathing breathlessness labored respiratory retractions tachypnea';
    '759_89', [242 1272 1425 1426], 'beckwith syndrome wiedemann williams';
    '753_0', [140 504 505 676 1194], 'absent dysplasia dysplastic hypoplastic solitary';
    '786_2', [393 394], 'cough coughing';
    'V72_5', [539 1126 1144], 'examination routine screening';
    '511_9', [513 514], 'effusion effusions';
    '596_8', [255 256 1313 1314 1315], 'bladder bladder; trabeculated trabeculation trabeculations';
    '599_0', [412 1374 1375], 'cystitis uti utis';
    '518_0', [220 340 341], 'atelectasis collapse collapsed';
    '593_5', [667 668 828 829], 'hydroureter hydroureteronephrosis megaureter megaureters';
    'V13_09', [654 1073 1367], 'history reflux urinary';
    '791_0', [1014], 'proteinuria';
    '789_00', [134 135 917], 'abdomen abdominal pain';
    '593_1', [351 674], 'compensatory hypertrophy';
    '462', [954 1199 1299], 'pharyngitis sore throat';
    '592_0', [282 283 869 1227 1228], 'calculi calculus nephrolithiasis stone stones';
    '786_59', [316 917 1223], 'chest pain sternal';
    '785_6', [151 801 802 879], 'adenopathy lymph lymphadenopathy nodes';
    'V67_09', [596 597 987 1078], 'follow-up followup postoperative reimplantation';
    '795_5', [990], 'ppd';
    '789_09', [135 586 1028], 'abdominal flank quadrant';
    '786_50', [316 917], 'chest pain';
    '596_54', [872], 'neurogenic';
    '787_03', [519 1407], 'emesis vomiting';
    'V42_0', [1325], 'transplant';
    '786_05', [266 1160], 'breath shortness';
    '753_21', [750 1025 1026 1359], 'junction pyeloplasty pyeloplastys ureteropelvic';
    '783_0', [198], 'appetite';
    '277_00', [307 411 574], 'cf cystic fibrosis';
    '780_6', [566 572 573], 'febrile fever fevers';
    '486', [373 710 711 969 970], 'consolidation infiltrate infiltrates pneumonia pneumonias';
    '788_41', [606 607], 'frequency frequent';
    'V13_02', [654 1374 1375], 'history uti utis';
    '493_90', [214 215], 'asthma asthmatic';
    '788_30', [141 525 700 1419], 'accidents enuresis incontinence wetting';
    '753_3', [499 500 501 658], 'duplex duplicated duplication horseshoe';
    '593_89', [286 511 940 1022], 'caliectasis ectasia pelvicaliceal pyelectasis';
    '758_6', [1335], 'turner';
    '741_90', [250 830 860 1205], 'bifida meningomyelocele myelomeningocele spina';
    '591', [664 665 666 668], 'hydronephrosis hydronephrosis; hydronephrotic hydroureteronephrosis';
    '599_7', [646], 'hematuria';
    '279_12', [167 1428], 'aldrich wiskott';
    '786_07', [1420 1421], 'wheeze wheezing';
};
if nargin<2
    codes=tableData(:,1);
else
    codes=regexprep(cellstr(codes),'^Class-[0-9]+-','');
end
d=1449;
if nargin>0
    vocabulary=cellstr(vocabulary);
    d=numel(vocabulary);
end
P=sparse(d,numel(codes));
for j=1:numel(codes)
    row=find(strcmp(tableData(:,1),codes{j}),1);
    if isempty(row), continue; end
    if nargin==0
        ids=tableData{row,2};
    else
        ids=find(ismember(vocabulary,strsplit(tableData{row,3})));
    end
    if ~isempty(ids), P(ids,j)=1; end
end
end
