function v13_horizon(id,folder,out,seeds,block)
%V13_HORIZON Double the refinement budget for paired and ordinary fits.
% No selection between the primary and extended endpoints.
if nargin<2, folder='data'; end
if nargin<3, out='horizon'; end
if nargin<4, seeds=281:286; end
if nargin<5, block='sync'; end
if ~exist(out,'dir'), mkdir(out); end
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
s=load(fullfile(folder,[id '.mat'])); X=s.X; y=s.y(:)'; K=max(y);
o=gdnmf_v13_config(X,K); o.max_iter=6;
switch block
case 'sync'
    names={'semi','fixed_left','fixed_right','fixed_both'};
case 'ordinary'
    names={'semi'};
otherwise
    error('Unknown horizon comparison.');
end
gdnmf_paired_trials(id,X,y,K,o,out,seeds,block,names);
end
