function v17_suite(id,folder,out,seeds,profile)
%V17_SUITE Ordinary and frozen models with a common random start per seed.
if nargin<2, folder='data'; end
if nargin<3, out='runs'; end
if nargin<4, seeds=701:706; end
if nargin<5, profile='v17'; end
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
if ~exist(fullfile(out,'traces'),'dir'), mkdir(fullfile(out,'traces')); end
s=load(fullfile(folder,[id '.mat'])); X=s.X; y=s.y(:)'; K=max(y);
if strcmp(profile,'v16')
    o=gdnmf_v16_config(X,K);
    blocks={'full16','sync16'};
else
    assert(strcmp(profile,'v17'),'Unknown profile.');
    o=gdnmf_v17_config(X,K);
    blocks={'full17','sync17'};
end
o.reuse_full=true;
names={{'unsup','semi','basis','feature'},{'semi','fixed_left','fixed_right','fixed_both'}};
gdnmf_paired_trials(id,X,y,K,o,out,seeds,blocks,names);
end
