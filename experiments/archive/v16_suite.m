function v16_suite(id,folder,out,seeds,profile)
%V16_SUITE Paired starts, shortened chains and synchronized freeze controls.
if nargin<2, folder='data'; end
if nargin<3, out='v16'; end
if nargin<4, seeds=601:606; end
if nargin<5, profile='v16'; end
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
if ~exist(fullfile(out,'traces'),'dir'), mkdir(fullfile(out,'traces')); end
s=load(fullfile(folder,[id '.mat'])); X=s.X; y=s.y(:)'; K=max(y);
if strcmp(profile,'v15')
    o=gdnmf_v15_config(X,K);
    blocks={'ref15','sync'};
else
    assert(strcmp(profile,'v16'),'Unknown profile.');
    o=gdnmf_v16_config(X,K);
    blocks={'full16','sync16'};
end
regular={'unsup','semi','basis','feature'};
o.reuse_full=true;
models={regular,{'semi','fixed_left','fixed_right','fixed_both'}};
gdnmf_paired_trials(id,X,y,K,o,out,seeds,blocks,models);
end
