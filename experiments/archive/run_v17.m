function run_v17(folder,out,datasets)
%RUN_V17 Run the paired V16/V17 study. Use a fresh output directory.
if nargin<1, folder='data'; end
if nargin<2, out='runs'; end
if nargin<3, datasets={'Y','O','C','AR','P27'}; end
for id=datasets
    for profile={'v16','v17'}
        v17_suite(id{1},folder,out,701:706,profile{1});
    end
end
end
