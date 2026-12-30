function run_v14(folder,out,ids)
%RUN_V14 Paired six-mask study and two sets of 40 additional Yale masks.
if nargin<1, folder='data'; end
if nargin<2, out='v14'; end
if nargin<3, ids={'Y','O','AR','C','P27'}; end
for key=ids
    d=key{1};
    for b={'control','ordinary13','sync13','primary','sync','parallel14','sync_parallel'}
        v14_suite(d,folder,fullfile(out,'runs'),321:326,b{1});
    end
    v10_holdout(d,folder,fullfile(out,'hidden'),321:326,'sync',14);
    v14_timing(d,folder,fullfile(out,'timing'));
    v14_parallel_timing(d,folder,fullfile(out,'parallel_timing'));
    v14_confirmation(d,folder,fullfile(out,'confirmation'));
end
if any(strcmp(ids,'Y'))
    v14_stability(folder,fullfile(out,'stability'));
    v14_contrast(folder,fullfile(out,'contrast'));
end
end
