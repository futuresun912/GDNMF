function v13_suite(id,folder,out,seeds,block)
%V13_SUITE Six paired masks. Keep the previous solver and H-only control.
if nargin<2, folder='data'; end
if nargin<3, out='v13_runs'; end
if nargin<4, seeds=281:286; end
if nargin<5, block='primary'; end
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
if ~exist(out,'dir'), mkdir(out); end
s=load(fullfile(folder,[id '.mat'])); X=s.X; y=s.y(:)'; K=max(y);
o=gdnmf_v13_config(X,K);
quartet={'semi','fixed_left','fixed_right','fixed_both'};
switch block
case 'control'
    o=gdnmf_v12_config(X,K);
    names={'unsup','semi','code'};
case 'primary'
    names={'unsup','semi','shuffled','plain'};
case 'factor'
    names=[quartet,{'feature','basis'}];
case 'sync12'
    o=gdnmf_v12_config(X,K,'code');
    names=quartet;
case 'sync'
    names=quartet;
otherwise
    error('Unknown V13 block.');
end
gdnmf_paired_trials(id,X,y,K,o,out,seeds,block,names);
end
