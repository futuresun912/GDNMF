function v12_suite(id,folder,out,seeds,block)
%V12_SUITE Compare V11 and V12 with paired label masks and starting factors.
% sync11 and sync share steps within each solver version independently.
if nargin<2, folder='data'; end
if nargin<3, out='v12_runs'; end
if nargin<4, seeds=241:246; end
if nargin<5, block='joint'; end
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
if ~exist(out,'dir'), mkdir(out); end
data=load(fullfile(folder,[id '.mat'])); X=data.X; y=data.y(:)';
K=max(y);
factorial={'semi','fixed_left','fixed_right','fixed_both'};
switch block
case 'control'
    o=gdnmf_v11_config(X,K);
    names=[factorial,{'unsup','feature','basis'}];
case 'joint'
    o=gdnmf_v12_config(X,K);
    names={'pre','start','unsup','semi','shuffled','code','steady'};
case 'factor'
    o=gdnmf_v12_config(X,K);
    names=[factorial,{'feature','basis'}];
case 'short'
    o=gdnmf_v12_config(X,K,'short');
    names={'unsup','semi'};
case 'sync11'
    o=gdnmf_v11_config(X,K);
    names=factorial;
case 'sync'
    o=gdnmf_v12_config(X,K);
    names=factorial;
otherwise
    error('Unknown comparison block.');
end
gdnmf_paired_trials(id,X,y,K,o,out,seeds,block,names);
end
