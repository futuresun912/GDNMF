function v16_cross(id,folder,out,seeds)
%V16_CROSS Match steps across versions and within both quartets.
if nargin<2, folder='data'; end
if nargin<3, out='cross'; end
if nargin<4, seeds=601:606; end
assert(any(strcmp(id,{'O','Y'})));
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
if ~exist(out,'dir'), mkdir(out); end
s=load(fullfile(folder,[id '.mat'])); X=s.X; y=s.y(:)'; K=max(y);
opts={gdnmf_v15_config(X,K),gdnmf_v16_config(X,K)};
gdnmf_cross_trials(X,y,K,opts,{'v15','v16'},id,out,seeds,min(.2,opts{1}.step));
end
