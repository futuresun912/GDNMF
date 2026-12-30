function run_suite(name,part,data,out)
%RUN_SUITE Run one dataset and one group of experiments from the README.
if nargin<3, data='data'; end
if nargin<4, out='runs'; end
if ~exist(out,'dir'), mkdir(out); end
s=load(fullfile(data,[name '.mat'])); X=single(s.X); y=double(s.y(:));
K=max(y); n=numel(y);
o=preset(name);
switch part
case 'main'
    variants={'unsup','semi'}; seeds=1:5;
case 'control'
    variants={'random0','random10','no_diffusion'}; seeds=1:3;
case 'ablation'
    variants={'basis_only','feature_only','linear_only','deep_only'}; seeds=1:3;
case 'depth'
    variants={'depth1','depth2','depth3','depth4','depth5'}; seeds=1;
case 'ratio'
    variants={'ratio10','ratio20','ratio30','ratio40'}; seeds=1:3;
case 'subsets'
    variants={'semi','linear_only','deep_only'}; seeds=1;
otherwise
    error('Unknown experiment');
end
fid=fopen(fullfile(out,[name '_' part '.csv']),'w');
assert(fid>=0,'Cannot write experiment output');
closer=onCleanup(@()fclose(fid)); %#ok<NASGU>
restore=rng; guard=onCleanup(@()rng(restore)); %#ok<NASGU>
fprintf(fid,['dataset,part,variant,classes,seed,n,q,rank,fit_s,eval_s,steps,stop,initial,final,reconstruction,supervision,' ...
    'repeat,acc,nmi,purity,unlab_acc,unlab_nmi,unlab_purity,start_acc,start_nmi,start_purity\n']);
classes=K;
if strcmp(part,'subsets'), classes=10:10:60; end
for k=classes
    A=X; truth=y;
    if k<K
        rng(1601,'twister'); order=randperm(K);
        [keep,ids]=ismember(y,order(1:k)); A=X(:,keep); truth=ids(keep);
    end
    n=numel(truth);
    for seed=seeds
        rng(31000+seed,'twister'); perm=randperm(n);
        for j=1:numel(variants)
            v=variants{j}; opt=o; opt.seed=41000+seed; ratio=.1;
            switch v
                case 'unsup', ratio=0;
                case 'random0', opt.init='random'; ratio=0;
                case 'random10', opt.init='random';
                case 'no_diffusion', opt.guidance=0;
                case 'basis_only', opt.max_L_right=1;
                case 'feature_only', opt.max_L_left=1;
                case 'linear_only', opt.branch='shallow';
                case 'deep_only', opt.branch='deep';
            end
            if strcmp(part,'depth')
                opt.alpha=100; opt.decay_rate=.3;
                opt.max_L_left=j; opt.max_L_right=j;
            elseif strcmp(part,'ratio')
                ratio=j/10;
            end
            idx=perm(1:ceil(n*ratio));
            start=tic; [H,m]=gdnmf_fit(A,idx,truth(idx),k,opt); fit=toc(start);
            start=tic;
            [sc,d]=gdnmf_evaluate(H,truth,k,10,51000+seed,idx);
            ev=toc(start);
            if isempty(m.start)
                init.all=nan(10,3);
            else
                [~,init]=gdnmf_evaluate(m.start,truth,k,10,51000+seed,idx);
            end
            assert(all(diff(m.history(:,1))<=0) && all(isfinite(H(:))) && all(H(:)>=0));
            for t=1:10
                fprintf(fid,['%s,%s,%s,%d,%d,%d,%d,%d,%.9g,%.9g,%d,%s,%.12g,%.12g,%.12g,%.12g,%d' ...
                    repmat(',%.12g',1,9) '\n'],name,part,v,k,seed,n,numel(idx),size(H,1),fit,ev, ...
                    numel(m.steps),m.stop,m.history(1,1),m.history(end,:),t,d.all(t,:),d.unlabeled(t,:),init.all(t,:));
            end
            fprintf('%s %s k=%d seed=%d fit=%.2f eval=%.2f ACC=%.4f NMI=%.4f P=%.4f\n',name,v,k,seed,fit,ev,sc);
            if exist('OCTAVE_VERSION','builtin'), fflush(fid); fflush(stdout); end
            clear m H
        end
    end
end
end
