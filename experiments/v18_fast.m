function v18_fast(id,folder,out,seeds)
%V18_FAST Check the observed-column preview alone on the main splits.
if nargin<2, folder='data'; end
if nargin<3, out='fast'; end
if nargin<4, seeds=801:806; end
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
if ~exist(fullfile(out,'traces'),'dir'), mkdir(fullfile(out,'traces')); end
s=load(fullfile(folder,[id '.mat'])); X=s.X; y=s.y(:)'; K=max(y);
o=gdnmf_v18_config(X,K,'fast');
gdnmf_paired_trials(id,X,y,K,o,out,seeds,'part_fast',{'semi'});
end
