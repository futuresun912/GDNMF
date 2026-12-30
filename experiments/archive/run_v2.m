function run_v2(folder,out)
%RUN_V2 Five matrices, paired ablations and the supplement checks.
if nargin<1, folder='data'; end
if nargin<2, out='paired_runs'; end
for name={'Y','O','C','P27','AR'}
    id=name{1};
    parts={'main','control','prototype'};
    if any(strcmp(id,{'O','Y','P27'})), parts=[parts {'ablation','depth','plain'}]; end
    if strcmp(id,'P27'), parts=[parts {'ratio','subset'}]; end
    if strcmp(id,'O'), parts=[parts {'hierarchy'}]; end
    for part=parts, paired_v2(id,part{1},folder,out); end
end
end
