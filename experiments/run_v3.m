function run_v3(folder,out)
%RUN_V3 Five benchmark matrices, paired architecture and supervision checks.
if nargin<1, folder='data'; end
if nargin<2, out='v3_runs'; end
for name={'Y','O','C','AR','P27'}
    id=name{1}; parts={'main','control','core'};
    if any(strcmp(id,{'Y','O','P27'}))
        parts=[parts {'structure','core_structure','depth'}];
    end
    if strcmp(id,'O'), parts=[parts {'hierarchy'}]; end
    if strcmp(id,'P27'), parts=[parts {'ratio','subset'}]; end
    for part=parts, paired_v3(id,part{1},folder,out); end
end
end
