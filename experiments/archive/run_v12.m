function run_v12(folder,out,ids)
%RUN_V12 Reproduce the six comparison blocks on each dataset.
if nargin<1, folder='data'; end
if nargin<2, out='v12_runs'; end
if nargin<3, ids={'Y','O','AR','C','P27'}; end
for key=ids
    for block={'control','joint','factor','sync11','sync','short'}
        v12_suite(key{1},folder,out,241:246,block{1});
    end
end
end
