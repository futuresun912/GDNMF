function run_v7(folder,out)
%RUN_V7 Recreate all fixed comparisons after experiments/prepare_data.py.
if nargin<1, folder='data'; end
if nargin<2, out='v7_runs'; end
for key={'Y','O','AR','C','P27'}
    id=key{1};
    for b={'release','reference','matched','cold','repair','fix25','main','confirm','late','random','structure','final','v6','ablate'}
        block=b{1};
        if any(strcmp(block,{'repair','fix25'})) && ~any(strcmp(id,{'O','P27'}))
            continue
        end
        if any(strcmp(block,{'structure','ablate'})) && ~any(strcmp(id,{'Y','O','P27'}))
            continue
        end
        switch block
        case 'release', seeds=121:126;
        case {'reference','matched'}, seeds=121:123;
        case 'repair', seeds=111:113;
        case 'confirm', seeds=101:103;
        case 'final', seeds=111:116;
        case {'v6','ablate'}, seeds=111:113;
        otherwise, seeds=81:83;
        end
        v7_suite(id,folder,out,seeds,block);
    end
    for seed=81:83
        blocks={'plain40','inertial40'};
        if mod(seed,2), blocks=fliplr(blocks); end
        for b=blocks, v7_suite(id,folder,out,seed,b{1}); end
    end
end
end
