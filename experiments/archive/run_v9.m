function run_v9(folder,out,ids)
%RUN_V9 Reproduce the five comparison blocks on each dataset.
if nargin<1, folder='data'; end
if nargin<2, out='v9_runs'; end
if nargin<3, ids={'Y','O','AR','C','P27'}; end
for key=ids
    for block={'control','matched','joint','factor','previous'}
        v9_suite(key{1},folder,out,181:186,block{1});
    end
end
end
