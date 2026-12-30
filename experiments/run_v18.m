function run_v18(folder,out,extras)
%RUN_V18 Paired V17 and V18 evaluation. Run setup_gdnmf first.
if nargin<1, folder='data'; end
if nargin<2, out='runs'; end
if nargin<3, extras=false; end
for d={'Y','O','C','AR','P27'}
    id=d{1};
    v18_suite(id,folder,fullfile(out,'trials'),fullfile(out,'centers'));
    if extras
        v18_fast(id,folder,fullfile(out,'fast'));
        v18_controls(id,folder,fullfile(out,'parts'));
        v18_controls(id,folder,fullfile(out,'confirm'),true);
        if any(strcmp(id,{'Y','O'})), v18_cross(id,folder,fullfile(out,'cross')); end
    end
end
end
