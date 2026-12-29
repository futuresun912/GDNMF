function run_v16(folder,out,datasets)
%RUN_V16 Full regular, shortened architecture and equal-step freeze study.
% Use a fresh destination. Different datasets can run in separate processes.
if nargin<1, folder='data'; end
if nargin<2, out='v16'; end
if nargin<3, datasets={'Y','O','C','AR','P27'}; end
for id=datasets
    for profile={'v15','v16'}
        v16_suite(id{1},folder,out,601:606,profile{1});
    end
end
end
