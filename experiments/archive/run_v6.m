function run_v6(folder,out)
%RUN_V6 Recreate paired V6 comparisons. Individual datasets may run separately.
if nargin<1, folder='data'; end
if nargin<2, out='v6_runs'; end
for dataset={'Y','AR','O','C','P27'}
    id=dataset{1};
    v6_suite(id,folder,out,11:13,'warm');
    v6_suite(id,folder,out,11,'random');
    v6_suite(id,folder,out,11:13,'speed');
    v6_suite(id,folder,out,21:23,'confirm');
    if any(strcmp(id,{'Y','O','P27'})), v6_suite(id,folder,out,21:23,'ablate'); end
end
v6_suite('AR',folder,out,[11:13 21:23],'width');
end
