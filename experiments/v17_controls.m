function v17_controls(id,folder,out,seeds,confirm)
%V17_CONTROLS Reverse the run order on even seeds and keep all ten starts.
% Compare the H preview, correction, centering and fixed kernel in isolation.
if nargin<2, folder='data'; end
if nargin<3, out='parts'; end
if nargin<5, confirm=false; end
if nargin<4 || isempty(seeds)
    if confirm, seeds=741:743; else, seeds=721:722; end
end
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
if ~exist(fullfile(out,'traces'),'dir'), mkdir(fullfile(out,'traces')); end
s=load(fullfile(folder,[id '.mat'])); X=s.X; y=s.y(:)'; K=max(y);
profiles={'v16','control','raw','oneway','refresh','joint'};
for seed=seeds
    names=profiles;
    if confirm
        % A separate comparison rotates each profile through all positions.
        names=circshift({'v16','control','joint'},[0,mod(seed,3)]);
    elseif mod(seed,2)==0
        names=fliplr(names);
    end
    for name=names
        if strcmp(name{1},'v16')
            o=gdnmf_v16_config(X,K);
        else
            o=gdnmf_v17_config(X,K,name{1});
        end
        gdnmf_paired_trials(id,X,y,K,o,out,seed,['part_' name{1}],{'semi'});
    end
end
end
