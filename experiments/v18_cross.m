function v18_cross(id,folder,out,seeds)
%V18_CROSS Match steps across versions and within both quartets.
if nargin<2, folder='data'; end
if nargin<3, out='cross'; end
if nargin<4, seeds=801:806; end
assert(any(strcmp(id,{'O','Y'})));
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
if ~exist(out,'dir'), mkdir(out); end
s=load(fullfile(folder,[id '.mat'])); X=s.X; y=s.y(:)'; K=max(y);
opts={gdnmf_v17_config(X,K),gdnmf_v18_config(X,K)};
gdnmf_cross_trials(X,y,K,opts,{'v17','v18'},id,out,seeds,min(.2,opts{1}.step));
end
