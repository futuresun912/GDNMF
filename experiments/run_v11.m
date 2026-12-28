function run_v11(folder,out,ids)
%RUN_V11 Reproduce the six comparison blocks on each dataset.
if nargin<1, folder='data'; end
if nargin<2, out='v11_runs'; end
if nargin<3, ids={'Y','O','AR','C','P27'}; end
for key=ids
    for block={'control','joint','factor','uniform','sync','short'}
        v11_suite(key{1},folder,out,221:226,block{1});
    end
end
end
