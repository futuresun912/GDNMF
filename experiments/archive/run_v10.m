function run_v10(folder,out,ids)
%RUN_V10 Reproduce the six comparison blocks on each dataset.
if nargin<1, folder='data'; end
if nargin<2, out='v10_runs'; end
if nargin<3, ids={'Y','O','AR','C','P27'}; end
for key=ids
    for block={'control','mu','local','joint','factor','previous'}
        v10_suite(key{1},folder,out,201:206,block{1});
    end
end
end
