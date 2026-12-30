function v9_suite(id,folder,out,seeds,block)
%V9_SUITE Graph-free paired trials with the same label masks and starts.
if nargin<2, folder='data'; end
if nargin<3, out='v9_runs'; end
if nargin<4, seeds=181:186; end
if nargin<5, block='joint'; end
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
if ~exist(out,'dir'), mkdir(out); end
data=load(fullfile(folder,[id '.mat'])); X=data.X; y=data.y(:)';
n=numel(y); K=max(y);
factorial={'semi','fixed_left','fixed_right','fixed_both'};
setup=0;
switch block
case 'control'
    o=gdnmf_v8_config(X,K);
    names={'unsup','semi'};
case 'previous'
    % Apply exactly the V8 refinement settings to a V9 pretraining fit.
    o=gdnmf_v9_config(X,K);
    names=[factorial,{'unsup'}];
case 'joint'
    o=gdnmf_v9_config(X,K);
    names={'pre','start','unsup','semi','shuffled'};
case 'factor'
    o=gdnmf_v9_config(X,K);
    names=[factorial,{'feature','basis'}];
case 'matched'
    o=gdnmf_v9_config(X,K,'matched');
    names=[factorial,{'shuffled','unsup'}];
otherwise
    error('Unknown comparison block.');
end
damping=o.damping;
for seed=seeds
    rng(151000+seed,'twister'); perm=randperm(n); q=ceil(.1*n);
    J=perm(1:q); T=perm(q+1:end);
    rng(181000+seed,'twister'); order=randperm(q);
    o.seed=161000+seed;
    ts=cputime; timer=tic;
    a=gdnmf_pretrain(X,o); assert(~a.warm);
    pre=toc(timer); preCPU=cputime-ts;
    for j=1:numel(a.trace)
        assert(all(isfinite(a.trace{j})) && all(diff(a.trace{j})<=0));
    end
    total=sum(cellfun(@numel,a.trace));
    if isfield(a,'warmup_trace')
        assert(all(diff(a.warmup_trace)<=0));
        assert(isempty(a.trace{1}) || a.trace{1}(1)<=a.linear_initial);
        total=total+numel(a.warmup_trace);
    end
    path=fullfile(out,sprintf('%s_%s_%03d.csv',id,block,seed));
    fid=fopen(path,'w'); assert(fid>=0); file=onCleanup(@()fclose(fid));
    fprintf(fid,['dataset,block,model,seed,n,classes,q,alpha,decay,rank,damping,pre_steps,steps,stop,' ...
        'setup_s,pre_s,pre_cpu,fit_s,fit_cpu,eval_s,initial,loss,reconstruction,supervision,' ...
        'head_acc,drift,step_sum,chain_step_sum,chain_gain,reset_left,reset_right,reset_both,' ...
        'repeat,acc,nmi,purity,free_acc,free_nmi,free_purity,head_macro,majority,coverage\n']);
    for it=names
        name=it{1}; b=o; cache=a; I=J; L=y(J); fit=0; cpu=0; steps=0; stop='frozen';
        if strcmp(block,'previous')
            b=gdnmf_v8_config(X,K); b.seed=o.seed; b.decay_rate=o.decay_rate;
        end
        diag=nan(1,12); extra=nan(1,3);
        if any(strcmp(name,{'pre','start','unsup'}))
            I=[]; L=[]; b.alpha=0;
        end
        switch name
        case 'pre', H=a.G{2};
        case 'start'
            b.max_iter=0;
            H=gdnmf_paper(X,[],[],K,b,a);
            initialH=H;
        otherwise
            switch name
            case 'fixed_left', b.freeze_left=true;
            case 'fixed_right', b.freeze_right=true;
            case 'fixed_both', b.freeze_left=true; b.freeze_right=true;
            case 'feature', b.left=1;
            case 'basis', b.right=1;
            case 'shuffled', L=L(order);
            end
            ts=cputime; timer=tic;
            [H,m]=gdnmf_paper(X,I,L,K,b,cache);
            fit=toc(timer); cpu=cputime-ts;
            h=m.history;
            assert(all(isfinite(h(:))) && all(diff(h(:,1))<=0));
            assert(all(m.encoder_loss<=h(1:end-1,1)) && all(h(2:end,1)<=m.encoder_loss));
            if strcmp(block,'joint'), assert(isequal(initialH,m.init)); end
            if strcmp(name,'semi'), initial=h(1,:); end
            if any(strcmp(name,{'fixed_left','fixed_right','fixed_both'}))
                assert(isequal(initial,h(1,:)),'Mismatched starting objective.');
            end
            steps=numel(m.steps); stop=m.stop;
            acc=nan;
            if ~isempty(I)
                pred=gdnmf_predict(m,T);
                targets=reshape(y(T),[],1);
                hits=pred(:)==targets; acc=mean(hits);
                train=accumarray(L(:),1,[K 1]);
                test=accumarray(targets,1,[K 1]);
                correct=accumarray(targets,double(hits),[K 1]);
                [~,major]=max(train);
                extra=[mean(correct(test>0)./test(test>0)),mean(targets==major),mean(train(targets)>0)];
            end
            drift=norm(double(H-m.init),'fro')/max(eps,norm(double(m.init),'fro'));
            scale=0; gain=0; reset=nan(1,3);
            if isfield(m,'chain_loss')
                assert(all(m.chain_loss<=h(1:end-1,1)) && all(m.encoder_loss<=m.chain_loss));
                scale=sum(m.chain_steps);
                gain=sum(h(1:end-1,1)-m.chain_loss);
            end
            if strcmp(block,'joint') && any(strcmp(name,{'unsup','semi'}))
                costs=v8_reset_diagnostic(X,I,L,K,a,m);
                reset=costs(2:4,1)';
            end
            diag=[h(1,1) h(end,:) acc drift sum(m.steps) scale gain reset];
        end
        assert(all(isfinite(H(:))) && all(H(:)>=0));
        timer=tic; [v,r]=gdnmf_evaluate(H,y,K,10,171000+seed,J,96); ev=toc(timer);
        for t=1:10
            fprintf(fid,['%s,%s,%s,%d,%d,%d,%d,%g,%g,%d,%g,%d,%d,%s' repmat(',%.12g',1,18) ...
                 ',%d' repmat(',%.12g',1,9) '\n'],id,block,name,seed,n,K,numel(I),b.alpha,b.decay_rate, ...
                 size(H,1),damping,total,steps,stop,setup,pre,preCPU,fit,cpu,ev,diag,t,r.all(t,:),r.unlabeled(t,:),extra);
        end
        fprintf('%s %s %d %s %.4f %.4f %.4f fit %.2f\n',id,block,seed,name,v,fit);
        if exist('OCTAVE_VERSION','builtin'), fflush(fid); fflush(stdout); end
    end
    clear file
end
end
