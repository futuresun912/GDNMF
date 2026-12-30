function run_v19(folder,out,ids,seeds,phase)
%RUN_V19 Paired, rotated-order evaluation and independent freeze controls.
% run_v19() runs all five datasets. Use run_v19('data','smoke',{'Y'},901)
% for a single split. Run in an empty directory for a fresh study.
if nargin<1, folder='data'; end
if nargin<2, out='runs/v19'; end
if nargin<3, ids={'Y','O','AR','C','P27'}; end
if nargin<4, seeds=901:906; end
if nargin<5, phase='all'; end
assert(any(strcmp(phase,{'all','main','controls'})));
validateattributes(seeds,{'numeric'},{'row','integer','>=',901,'<=',906,'nonempty'});
assert(numel(unique(seeds))==numel(seeds));
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
dest=fullfile(out,'trials'); centers=fullfile(out,'centers');
for path={fullfile(dest,'traces'),centers}
    if ~exist(path{1},'dir'), mkdir(path{1}); end
end
for dataset=ids
    id=dataset{1};
    d=load(fullfile(folder,[id '.mat']),'X','y'); X=d.X; y=d.y(:)'; K=max(y);
    options={gdnmf_v17_config(X,K),gdnmf_v18_config(X,K,'fast'),gdnmf_options(X,K)};
    tags={'ref','fast','final'};
    if ~strcmp(phase,'controls')
        for seed=seeds
            order=circshift(1:3,[0 mod(seed-901,3)]);
            for k=order
                models={'semi'};
                if k==3, models={'unsup','semi'}; end
                gdnmf_paired_trials(id,X,y,K,options{k},dest,seed,tags{k},models);
            end
        end
    end
    if ~strcmp(phase,'main')
        o=options{3}; o.center_folder=centers;
        names={{'basis','feature','shuffled'},{'semi','fixed_left','fixed_right','fixed_both'}};
        gdnmf_paired_trials(id,X,y,K,o,dest,seeds(seeds<=903),{'ablate','sync'},names);
    end
end
end
