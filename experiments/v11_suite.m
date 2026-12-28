function v11_suite(id,folder,out,seeds,block)
%V11_SUITE Random-start paired trials with the same label masks and starts.
if nargin<2, folder='data'; end
if nargin<3, out='v11_runs'; end
if nargin<4, seeds=221:226; end
if nargin<5, block='joint'; end
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
if ~exist(out,'dir'), mkdir(out); end
data=load(fullfile(folder,[id '.mat'])); X=data.X; y=data.y(:)';
K=max(y);
factorial={'semi','fixed_left','fixed_right','fixed_both'};
switch block
case 'control'
    o=gdnmf_v10_config(X,K);
    names=[factorial,{'unsup','feature','basis'}];
case 'joint'
    o=gdnmf_v11_config(X,K);
    names={'pre','start','unsup','semi','shuffled'};
case 'factor'
    o=gdnmf_v11_config(X,K);
    names=[factorial,{'feature','basis'}];
case 'short'
    o=gdnmf_v11_config(X,K,'short');
    names={'unsup','semi'};
case 'uniform'
    o=gdnmf_v11_config(X,K,'uniform');
    names=factorial;
case 'sync'
    o=gdnmf_v11_config(X,K);
    names=factorial;
otherwise
    error('Unknown comparison block.');
end
gdnmf_paired_trials(id,X,y,K,o,out,seeds,block,names);
end
