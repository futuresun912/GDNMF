function run_v8(folder,out,ids)
%RUN_V8 All study blocks. Each dataset can also run in its own process.
if nargin<1, folder='data'; end
if nargin<2, out='v8_runs'; end
if nargin<3, ids={'Y','O','AR','C','P27'}; end
for key=ids
    id=key{1};
    for b={'joint','factor','control'}
        v8_suite(id,folder,out,161:166,b{1});
    end
    v8_suite(id,folder,out,161:163,'raw');
    v8_suite(id,folder,out,141:146,'main');
    for b={'paired','coupled','cold','graph','sensitivity'}
        v8_suite(id,folder,out,141:143,b{1});
    end
end
end
