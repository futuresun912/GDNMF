function v18_controls(id,folder,out,confirm)
%V18_CONTROLS Compare preview and gradient coupling at a fixed training budget.
if nargin<2, folder='data'; end
if nargin<4, confirm=false; end
if confirm
    profiles={'v17','fast','joint'}; seeds=841:843;
    if nargin<3, out='confirm'; end
else
    profiles={'v17','fast','coupled','joint'}; seeds=821:822;
    if nargin<3, out='parts'; end
end
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
if ~exist(fullfile(out,'traces'),'dir'), mkdir(fullfile(out,'traces')); end
s=load(fullfile(folder,[id '.mat'])); X=s.X; y=s.y(:)'; K=max(y);
for seed=seeds
    order=profiles;
    if confirm
        order=circshift(order,[0,mod(seed,3)]);
    elseif mod(seed,2)==0
        order=fliplr(order);
    end
    for tag=order
        if strcmp(tag{1},'v17'), o=gdnmf_v17_config(X,K);
        else, o=gdnmf_v18_config(X,K,tag{1}); end
        gdnmf_paired_trials(id,X,y,K,o,out,seed,['part_' tag{1}],{'semi'});
    end
end
end
