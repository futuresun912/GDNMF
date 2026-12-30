function v18_suite(id,folder,out,centers,seeds,profiles)
%V18_SUITE Alternate the run order and retain both clustering protocols.
if nargin<2, folder='data'; end
if nargin<3, out='trials'; end
if nargin<4, centers='centers'; end
if nargin<5, seeds=801:806; end
if nargin<6, profiles={'v17','v18'}; end
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
s=load(fullfile(folder,[id '.mat'])); X=s.X; y=s.y(:)'; K=max(y);
if ~isempty(centers) && ~exist(centers,'dir'), mkdir(centers); end
if ~exist(fullfile(out,'traces'),'dir'), mkdir(fullfile(out,'traces')); end
names={{'unsup','semi','basis','feature'},{'semi','fixed_left','fixed_right','fixed_both'}};
for seed=seeds
    order=profiles;
    if mod(seed,2)==0, order=fliplr(order); end
    for profile=order
        switch profile{1}
        case 'v17', o=gdnmf_v17_config(X,K);
        case 'v18', o=gdnmf_v18_config(X,K);
        otherwise, error('Expected v17 or v18.');
        end
        o.reuse_full=true; o.center_folder=centers;
        num=profile{1}(2:end);
        gdnmf_paired_trials(id,X,y,K,o,out,seed,{['full' num],['sync' num]},names);
    end
end
end
