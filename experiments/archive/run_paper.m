function run_paper(folder,out)
%RUN_PAPER Main comparisons, fixed-budget controls and supplement checks.
if nargin<1, folder='data'; end
if nargin<2, out='paper_runs'; end
if ~exist(out,'dir'), mkdir(out); end
for entry={'Y','AR','O','C','P27'}
    id=entry{1}; input=load(fullfile(folder,[id '.mat']),'X');
    o=gdnmf_paper_config(); o.seed=161001; o.left=5; o.right=5;
    timer=tic; a=gdnmf_pretrain(input.X,o); dur=toc(timer);
    tmp=struct('a',a,'dur',dur);
    paper_suite(id,'paper',folder,out,1,tmp);
    if any(strcmp(id,{'Y','O','P27'}))
        paper_suite(id,'structure',folder,out,1,tmp);
        paper_suite(id,'warm_check',folder,out);
    end
    if strcmp(id,'P27')
        paper_suite(id,'ratios',folder,out,1,tmp);
        paper_suite(id,'warm_ratios',folder,out);
        paper_suite(id,'subset',folder,out);
    end
    clear a input tmp
    paper_suite(id,'scale',folder,out);
    paper_suite(id,'warm',folder,out);
    paper_suite(id,'alpha_demo',folder,out);
    paper_suite(id,'warm_raw',folder,out);
    paper_suite(id,'raw_short',folder,out);
end
end
