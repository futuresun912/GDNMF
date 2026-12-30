function run_v15(folder,out,ids)
%RUN_V15 Six paired seeds on five datasets, twelve more for COIL20.
if nargin<1, folder='data'; end
if nargin<2, out='v15'; end
if nargin<3, ids={'Y','O','AR','C','P27'}; end
for key=ids
    d=key{1};
    v15_suite(d,folder,fullfile(out,'runs'),501:506,'v14');
    v15_suite(d,folder,fullfile(out,'runs'),501:506,'v15');
    if strcmp(d,'O')
        v15_suite(d,folder,fullfile(out,'stress'),521:532,'stress');
        v15_cross(folder,fullfile(out,'cross'));
    end
    if any(strcmp(d,{'Y','O','P27'}))
        v15_geometry(d,folder,fullfile(out,'geometry'));
    end
    v15_timing(d,folder,fullfile(out,'clock'));
end
end
