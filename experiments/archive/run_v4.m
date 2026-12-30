function run_v4(folder,out)
%RUN_V4 Reproduce paired results. See time_v4 for separate timing trials.
if nargin<1, folder='data'; end
if nargin<2, out='v4_runs'; end
for name={'Y','O','C','P27','AR'}
    id=name{1};
    paired_v4(id,'main',folder,out);
    paired_v4(id,'v3',folder,out);
    if any(strcmp(id,{'Y','O','P27'}))
        paired_v4(id,'structure',folder,out);
    end
end
paired_v4('P27','subset',folder,out);
paired_v4('P27','ratio',folder,out);
end
