function v7_suite(id,folder,out,seeds,block)
%V7_SUITE Compare fixed configurations with shared splits and k-means draws.
if nargin<2, folder='data'; end
if nargin<3, out='v7_runs'; end
if nargin<4, seeds=121:126; end
if nargin<5, block='release'; end
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
if ~exist(out,'dir'), mkdir(out); end
s=load(fullfile(folder,[id '.mat'])); X=s.X; y=s.y(:)'; n=numel(y); K=max(y);
o=gdnmf_v7_config(X,K);
% Keep historical development blocks replayable, including the
% single-start eigensolver which may miss repeated eigenvalues.
if any(strcmp(block,{'final','ablate','repair'}))
    o.whitening=.30;
elseif ~any(strcmp(block,{'release','matched','reference'}))
    o.whitening=.25;
end
o.preserve_components=any(strcmp(block,{'release','matched','repair','fix25'}));
switch block
case {'final','release'}
    names={'seed','layer1','pre','unsup','semi','shuffled'};
case {'v6','reference'}
    o=gdnmf_v6_config('fast');
    names={'unsup','semi'};
case 'main'
    names={'seed','layer1','pre','unsup','semi','shuffled','decoded'};
case {'confirm','repair','fix25'}
    names={'unsup','semi'};
case {'structure','ablate','matched','cold'}
    if strcmp(block,'cold'), o.pre_iter=40; o.right_iter=40; o.momentum=.8; end
    names={'semi','fixed_left','fixed_right','fixed_both','collapsed','feature','basis','shallow','deep'};
case 'late'
    names={'pre','unsup','semi'};
case {'plain40','inertial40'}
    o.pre_iter=40; o.right_iter=40;
    if strcmp(block,'inertial40'), o.momentum=.8; else, o.momentum=0; end
    names={'unsup','semi'};
case 'random'
    names={'pre','unsup','semi'};
otherwise
    error('Unknown V7 experiment.');
end
P=[]; setup=0; mode='early';
if any(strcmp(block,{'late','random'})), mode=block; end
if any(strcmp(block,{'plain40','inertial40','cold'})), mode='random'; end
if any(strcmp(block,{'v6','reference'}))
    timer=tic; P=paper_seed(X,K,id,o); setup=toc(timer);
elseif ~strcmp(mode,'random')
    timer=tic; P=gdnmf_spectral(X,K,o); setup=toc(timer);
end
for seed=seeds
    rng(151000+seed,'twister'); p=randperm(n); q=ceil(.1*n); J=p(1:q); T=p(q+1:end);
    rng(181000+seed,'twister'); order=randperm(q);
    o.seed=161000+seed;
    timer=tic;
    if any(strcmp(block,{'v6','reference'}))
        a=gdnmf_pretrain(X,o,P);
    else
        a=gdnmf_start(X,K,o,mode,P);
    end
    pre=toc(timer);
    if ~any(strcmp(block,{'v6','reference'}))
        assert(isequal(a.S,eye(size(a.S),class(X))) && isempty(a.trace{2}));
    end
    if any(strcmp(block,{'inertial40','cold'}))
        for j=1:numel(a.trace), assert(all(diff(a.trace{j})<=0)); end
    end
    path=fullfile(out,sprintf('%s_%s_%03d.csv',id,block,seed));
    fid=fopen(path,'w'); assert(fid>=0); file=onCleanup(@()fclose(fid));
    fprintf(fid,['dataset,block,model,seed,n,classes,q,alpha,decay,rank,pre_steps,steps,stop,' ...
        'setup_s,pre_s,fit_s,fit_cpu,eval_s,initial,loss,reconstruction,supervision,head_acc,drift,' ...
        'repeat,acc,nmi,purity,free_acc,free_nmi,free_purity\n']);
    for it=names
        name=it{1}; I=J; L=y(I); b=o; cache=a; fit=0; cpu=0; steps=0; stop='frozen';
        diagnostic=nan(1,6);
        if any(strcmp(name,{'seed','layer1','pre','unsup','decoded'}))
            I=[]; L=[]; b.alpha=0;
        end
        switch name
        case 'seed', H=P;
        case 'layer1', H=a.G{1};
        case 'pre', H=a.G{2};
        case 'decoded', H=decoded;
        otherwise
            switch name
            case 'shuffled', L=L(order);
            case 'fixed_left', b.freeze_left=true;
            case 'fixed_right', b.freeze_right=true;
            case 'fixed_both', b.freeze_left=true; b.freeze_right=true;
            case 'collapsed'
                b.left=1;
                cache.F{1}=(a.F{2}*a.L{1}).^2;
            case 'feature', b.left=1;
            case 'basis', b.right=1;
            case {'shallow','deep'}, b.branch=name;
            end
            briefly=cputime; timer=tic;
            [H,m]=gdnmf_paper(X,I,L,K,b,cache);
            fit=toc(timer); cpu=cputime-briefly;
            assert(all(isfinite(m.history(:))) && all(diff(m.history(:,1))<=0));
            assert(all(m.encoder_loss<=m.history(1:end-1,1)) && all(m.history(2:end,1)<=m.encoder_loss));
            if strcmp(name,'unsup'), decoded=m.G1; end
            if strcmp(name,'semi'), start=m.history(1,:); end
            if any(strcmp(name,{'fixed_left','fixed_right','fixed_both','collapsed'}))
                assert(isequal(m.history(1,:),start),'Mismatched initial loss.');
            end
            steps=numel(m.steps); stop=m.stop;
            acc=nan;
            if ~isempty(I), pred=gdnmf_predict(m,T); acc=mean(pred(:)==reshape(y(T),[],1)); end
            drift=norm(double(H-m.init),'fro')/max(eps,norm(double(m.init),'fro'));
            diagnostic=[m.history(1,1) m.history(end,:) acc drift];
        end
        assert(all(isfinite(H(:))) && all(H(:)>=0));
        timer=tic; [v,r]=gdnmf_evaluate(H,y,K,10,171000+seed,J,96); ev=toc(timer);
        for t=1:10
            fprintf(fid,['%s,%s,%s,%d,%d,%d,%d,%g,%g,%d,%d,%d,%s' repmat(',%.12g',1,11) ...
                 ',%d' repmat(',%.12g',1,6) '\n'],id,block,name,seed,n,K,numel(I),b.alpha,b.decay_rate, ...
                 size(H,1),sum(cellfun(@numel,a.trace)),steps,stop,setup,pre,fit,cpu,ev,diagnostic,t,r.all(t,:),r.unlabeled(t,:));
        end
        fprintf('%s %s %d %s %.4f %.4f %.4f fit %.2f\n',id,block,seed,name,v,fit);
        if exist('OCTAVE_VERSION','builtin'), fflush(fid); fflush(stdout); end
    end
    clear file
end
end
