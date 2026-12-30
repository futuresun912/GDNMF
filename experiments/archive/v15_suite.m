function v15_suite(id,folder,out,seeds,profile)
%V15_SUITE Shared random start for regular fits and equal-step ablations.
if nargin<2, folder='data'; end
if nargin<3, out='v15_runs'; end
if nargin<4, seeds=501:506; end
if nargin<5, profile='v15'; end
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
if ~exist(out,'dir'), mkdir(out); end
s=load(fullfile(folder,[id '.mat'])); X=s.X; y=s.y(:)'; K=max(y);
quartet={'semi','fixed_left','fixed_right','fixed_both'};
switch profile
case 'v14'
    o=gdnmf_v14_config(X,K,'parallel');
    blocks={'ref','sync_parallel'};
    models={{'unsup','semi','basis','feature'},quartet};
case 'v15'
    o=gdnmf_v15_config(X,K);
    blocks={'dual','sync'};
    models={{'semi','basis','feature','restart'},quartet};
case 'stress'
    o=gdnmf_v15_config(X,K);
    blocks={'stress'};
    models={{'semi','restart','metric','baseline'}};
otherwise
    error('Unknown V15 suite.');
end
gdnmf_paired_trials(id,X,y,K,o,out,seeds,blocks,models);
end
