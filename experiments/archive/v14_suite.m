function v14_suite(id,folder,out,seeds,block)
%V14_SUITE Paired fits and controlled freeze comparisons for V14.
if nargin<2, folder='data'; end
if nargin<3, out='v14_runs'; end
if nargin<4, seeds=321:326; end
if nargin<5, block='primary'; end
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
if ~exist(out,'dir'), mkdir(out); end
s=load(fullfile(folder,[id '.mat'])); X=s.X; y=s.y(:)'; K=max(y);
quartet={'semi','fixed_left','fixed_right','fixed_both'};
switch block
case 'primary'
    o=gdnmf_v14_config(X,K);
    names=[quartet,{'unsup','shuffled','parallel','feature','basis'}];
case 'sync'
    o=gdnmf_v14_config(X,K); names=quartet;
case 'sync13'
    o=gdnmf_v13_config(X,K); names=quartet;
case {'parallel14','sync_parallel'}
    o=gdnmf_v14_config(X,K,'parallel'); names=quartet;
case 'ordinary13'
    o=gdnmf_v13_config(X,K); names=quartet;
case 'control'
    o=gdnmf_v13_config(X,K); names={'unsup','semi'};
case 'matched'
    o=gdnmf_v14_config(X,K,'matched'); names={'semi'};
case 'lean'
    o=gdnmf_v14_config(X,K,'lean'); names={'unsup','semi'};
otherwise
    error('Unknown V14 block.');
end
gdnmf_paired_trials(id,X,y,K,o,out,seeds,block,names);
end
