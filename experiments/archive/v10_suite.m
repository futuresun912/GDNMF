function v10_suite(id,folder,out,seeds,block)
%V10_SUITE Random-start paired trials with the same label masks and starts.
if nargin<2, folder='data'; end
if nargin<3, out='v10_runs'; end
if nargin<4, seeds=201:206; end
if nargin<5, block='joint'; end
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
if ~exist(out,'dir'), mkdir(out); end
data=load(fullfile(folder,[id '.mat'])); X=data.X; y=data.y(:)';
K=max(y);
factorial={'semi','fixed_left','fixed_right','fixed_both'};
switch block
case 'control'
    o=gdnmf_v9_config(X,K);
    names={'unsup','semi'};
case 'previous'
    % The starting code and alpha match V10, the solver is V9.
    o=gdnmf_v10_config(X,K,'previous');
    names=[factorial,{'unsup'}];
case 'joint'
    o=gdnmf_v10_config(X,K);
    names={'pre','start','unsup','semi','shuffled'};
case 'factor'
    o=gdnmf_v10_config(X,K);
    names=[factorial,{'feature','basis'}];
case 'local'
    o=gdnmf_v10_config(X,K,'local');
    names={'semi'};
case 'mu'
    o=gdnmf_v10_config(X,K,'mu');
    names={'unsup','semi'};
otherwise
    error('Unknown comparison block.');
end
gdnmf_paired_trials(id,X,y,K,o,out,seeds,block,names);
end
