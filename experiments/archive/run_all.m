function run_all(data,out)
%RUN_ALL Full numerical study. The separate timing script needs the upstream source.
if nargin<1, data='data'; end
if nargin<2, out='runs'; end
for id={'Y','O','AR','C','P27'}
    name=id{1};
    run_suite(name,'main',data,out);
    run_suite(name,'control',data,out);
    long_control(name,data,out);
    if any(strcmp(name,{'Y','O','P27'}))
        run_suite(name,'ablation',data,out);
        run_suite(name,'depth',data,out);
    end
end
check_order(data,out);
end
