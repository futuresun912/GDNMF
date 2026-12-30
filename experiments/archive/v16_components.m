function v16_components(id,folder,out,seeds)
%V16_COMPONENTS Separate changes to the chains and the transported gradient.
% Ten starts per fit. Rotate order to reduce bias in the measured CPU times.
if nargin<2, folder='data'; end
if nargin<3, out='components'; end
if nargin<4, seeds=621:622; end
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
if ~exist(fullfile(out,'traces'),'dir'), mkdir(fullfile(out,'traces')); end
s=load(fullfile(folder,[id '.mat'])); X=s.X; y=s.y(:)'; K=max(y);
names={'v15','chain','filter','parallel','joint'};
for seed=seeds
    order=1:numel(names);
    if mod(seed,2)==0, order=fliplr(order); end
    for i=order
        if i==1
            o=gdnmf_v15_config(X,K);
        else
            o=gdnmf_v16_config(X,K,names{i});
        end
        gdnmf_paired_trials(id,X,y,K,o,out,seed,['part_' names{i}],{'semi'});
    end
end
end
