function gdnmf_paired_trials(id,X,y,K,o,out,seeds,block,names)
%GDNMF_PAIRED_TRIALS Shared V10–V19 evaluator, with one cache per seed.
% Call through the version-specific suite to set the study protocol and RNG guard.
% A cell array of blocks on the same options shares only the verified
% pretraining cache by default. With o.reuse_full=true, the first
% full fit in the step search also serves the ordinary semi model
% when stopping rules permit. Reuse its clustering only for identical
% codes within this seed. CSV rows charge shared work in full.
if ~iscell(block), block={block}; names={names}; end
assert(numel(names)==numel(block) && numel(unique(block))==numel(block));
sync=ismember(block,{'sync','sync11','sync12','sync13','sync_parallel','sync_joint','sync_tangent','sync16','sync17','sync18'});
reuse=false;
if isfield(o,'reuse_full')
    validateattributes(o.reuse_full,{'logical'},{'scalar'});
    reuse=o.reuse_full && any(sync) && ~isfield(o,'schedule') && ...
        any(cellfun(@(list)any(strcmp(list,'semi')),names(~sync)));
end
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
    shared=[];
    if reuse
        [path,items,initial]=v11_common_steps(X,J,y(J),K,o,a);
        shared=struct('schedule',path,'replay',{items},'initial',initial,'evaluation',[]);
        clear items initial
    end
    for z=1:numel(block)
        shared=run_block(id,X,y,K,o,out,seed,block{z},names{z},a,pre,preCPU,total,J,T,order,sync(z),shared);
    end
    clear shared
end
end

function shared=run_block(id,X,y,K,o,out,seed,block,names,a,pre,preCPU,total,J,T,order,sync,shared)
    n=numel(y); setup=0; damping=o.damping;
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
        if ~isempty(shared)
            o.schedule=shared.schedule; replay=shared.replay;
        elseif isfield(o,'predict_radius') || strcmp(block,'sync12')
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
    paired=sync && isfield(o,'center_folder') && ~isempty(o.center_folder);
    if paired
        filename=fullfile(o.center_folder,sprintf('%s_%s_%03d.csv',id,block,seed));
        cf=fopen(filename,'w'); assert(cf>=0);
        cleanupCenters=onCleanup(@()fclose(cf)); %#ok<NASGU>
        fprintf(cf,'dataset,seed,model,repeat,centers,loss,acc,nmi,purity,free_acc,free_nmi,free_purity\n');
    end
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
            item=[];
            if ~isempty(replay)
                assert(any(strcmp(name,{'semi','fixed_left','fixed_right','fixed_both'})));
                item=replay{1+b.freeze_left+2*b.freeze_right};
            elseif ~isempty(shared) && strcmp(name,'semi')
                item=shared.initial;
            end
            if isempty(item)
                ts=cputime; timer=tic;
                [H,m]=gdnmf_paper(X,I,L,K,b,cache);
                fit=toc(timer); cpu=cputime-ts;
            else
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
        if paired
            % Select the same center IDs from the label-free initial H.
            % Score the accepted fits directly, without replaying training.
            if strcmp(name,'semi')
                startH=m.init;
                [~,ref]=gdnmf_evaluate(startH,[],K,10,171000+seed,[],96,true,[],true);
            end
            assert(isequal(startH,m.init));
            [~,fixed]=gdnmf_evaluate(H,y,K,10,171000+seed,J,0,true,ref.centers);
            for t=1:10
                ids=strtrim(sprintf('%d ',ref.centers(:,t)));
                fprintf(cf,['%s,%d,%s,%d,%s,%.17g' repmat(',%.12g',1,6) '\n'], ...
                    id,seed,name,t,ids,h(end,1),fixed.all(t,:),fixed.unlabeled(t,:));
            end
        end
        canShare=~isempty(shared) && strcmp(name,'semi');
        if canShare && ~isempty(shared.evaluation) && isequal(H,shared.evaluation.H)
            e=shared.evaluation; v=e.v; r=e.r; ev=e.time;
        else
            timer=tic; [v,r]=gdnmf_evaluate(H,y,K,10,171000+seed,J,96); ev=toc(timer);
            if canShare, shared.evaluation=struct('H',H,'v',v,'r',r,'time',ev); end
        end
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
