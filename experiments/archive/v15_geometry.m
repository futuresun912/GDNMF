function v15_geometry(id,folder,out,seeds)
%V15_GEOMETRY Follow-up on the three Figure 2 datasets at fresh starts.
if nargin<2, folder='data'; end
if nargin<3, out='geometry'; end
if nargin<4, seeds=551:556; end
assert(any(strcmp(id,{'Y','O','P27'})));
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
if ~exist(out,'dir'), mkdir(out); end
s=load(fullfile(folder,[id '.mat'])); X=s.X; y=s.y(:)'; K=max(y);
models={{'semi','basis','feature'},{'semi','fixed_left','fixed_right','fixed_both'}};
for name={'joint','tangent'}
    o=gdnmf_v15_config(X,K,name{1});
    blocks={['arch_' name{1}],['sync_' name{1}]};
    gdnmf_paired_trials(id,X,y,K,o,out,seeds,blocks,models);
end
end
