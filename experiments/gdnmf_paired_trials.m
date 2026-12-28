function gdnmf_paired_trials(id,X,y,K,o,out,seeds,block,names)
%GDNMF_PAIRED_TRIALS Shared V10–V15 evaluator, with one cache per seed.
% Call through the version-specific suite to set the study protocol and RNG guard.
% A cell array of blocks on the same options shares only the verified
% pretraining cache. Each reported time charges it once. Each block
% resets its solver state and RNG-seeded clustering calls independently.
if ~iscell(block), block={block}; names={names}; end
assert(numel(names)==numel(block) && numel(unique(block))==numel(block));
n=numel(y);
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
    for z=1:numel(block)
        run_block(id,X,y,K,o,out,seed,block{z},names{z},a,pre,preCPU,total,J,T,order);
    end
end
end

function run_block(id,X,y,K,o,out,seed,block,names,a,pre,preCPU,total,J,T,order)
    n=numel(y); setup=0; damping=o.damping;
    sync=any(strcmp(block,{'sync','sync11','sync12','sync13','sync_parallel','sync_joint','sync_tangent'}));
    trace=isfield(o,'radii');
    if trace
        path=fullfile(out,'traces');
        if ~exist(path,'dir'), mkdir(path); end
        tf=fopen(fullfile(path,sprintf('%s_%s_%03d.csv',id,block,seed)),'w');
        assert(tf>=0); tracer=onCleanup(@()fclose(tf));
        fprintf(tf,'dataset,block,seed,model,iteration,step,rec_gain,before,encoder,after,reconstruction,prior_rec\n');
    end
    replay={};
    if sync
        o.tol=0;
        if isfield(o,'schedule'), o=rmfield(o,'schedule'); end
        if isfield(o,'predict_radius') || strcmp(block,'sync12')
            [o.schedule,replay]=v11_common_steps(X,J,y(J),K,o,a);
        else
            o.schedule=v11_common_steps(X,J,y(J),K,o,a);
        end
    end
    path=fullfile(out,sprintf('%s_%s_%03d.csv',id,block,seed));
    fid=fopen(path,'w'); assert(fid>=0); file=onCleanup(@()fclose(fid));
    fprintf(fid,['dataset,block,model,seed,n,classes,q,alpha,decay,rank,damping,pre_steps,steps,stop,' ...
        'setup_s,pre_s,pre_cpu,fit_s,fit_cpu,eval_s,initial,loss,reconstruction,supervision,' ...
        'head_acc,drift,step_sum,chain_step_sum,chain_gain,reset_left,reset_right,reset_both,' ...
        'repeat,acc,nmi,purity,free_acc,free_nmi,free_purity,head_macro,majority,coverage\n']);
    for it=names
        name=it{1}; b=o; cache=a; I=J; L=y(J); fit=0; cpu=0; steps=0; stop='frozen';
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
            case 'code', b.transport(2)=0;
            case 'steady', b.transport(4)=0;
            case 'plain', b.predict_radius=0;
            case 'parallel', b.predict_chains=false;
            case 'restart', b=rmfield(b,{'residual_view','residual_logit'});
            case 'metric', b.recover_step=false;
            case 'baseline'
                b=rmfield(b,{'residual_view','residual_logit'}); b.recover_step=false;
            end
            if isempty(replay)
                ts=cputime; timer=tic;
                [H,m]=gdnmf_paper(X,I,L,K,b,cache);
                fit=toc(timer); cpu=cputime-ts;
            else
                assert(any(strcmp(name,{'semi','fixed_left','fixed_right','fixed_both'})));
                item=replay{1+b.freeze_left+2*b.freeze_right};
                m=item.model; H=m.params.H; fit=item.time; cpu=item.cpu;
            end
            h=m.history;
            assert(all(isfinite(h(:))) && all(diff(h(:,1))<=0));
            assert(all(m.encoder_loss<=h(1:end-1,1)) && all(h(2:end,1)<=m.encoder_loss));
            if strcmp(block,'joint'), assert(isequal(initialH,m.init)); end
            if strcmp(name,'semi'), initial=h(1,:); end
            if any(strcmp(name,{'fixed_left','fixed_right','fixed_both'}))
                assert(isequal(initial,h(1,:)),'Mismatched starting objective.');
            end
            steps=numel(m.steps); stop=m.stop;
            if trace
                if sync, assert(isequal(o.schedule,m.steps)); end
                for t=1:steps
                    fprintf(tf,'%s,%s,%d,%s,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n', ...
                        id,block,seed,name,t,m.steps(t),m.encoder_rec_gain(t),h(t,1), ...
                        m.encoder_loss(t),h(t+1,1),h(t+1,2),h(t,2));
                end
            end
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
    if trace, clear tracer; end
    clear file
end
