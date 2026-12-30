function run_v13(folder,out,ids)
%RUN_V13 Generate the primary study, paired ablations, hidden entries and clocks.
if nargin<1, folder='data'; end
if nargin<2, out='v13'; end
if nargin<3, ids={'Y','O','AR','C','P27'}; end
for key=ids
    d=key{1};
    for b={'control','primary','factor','sync12','sync'}
        v13_suite(d,folder,fullfile(out,'runs'),281:286,b{1});
    end
    v10_holdout(d,folder,fullfile(out,'hidden'),281:286,'sync',13);
    v13_horizon(d,folder,fullfile(out,'horizon'));
    v13_horizon(d,folder,fullfile(out,'horizon'),281:286,'ordinary');
    v13_timing(d,folder,fullfile(out,'timing'));
end
if any(strcmp(ids,'Y')), v13_restarts(folder,fullfile(out,'restarts')); end
end
