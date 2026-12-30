function v8_suite(id,folder,out,seeds,block)
%V8_SUITE Paired random-start, spectral reference and factorial ablations.
if nargin<2, folder='data'; end
if nargin<3, out='v8_runs'; end
if nargin<4, seeds=161:166; end
if nargin<5, block='joint'; end
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
if ~exist(out,'dir'), mkdir(out); end
data=load(fullfile(folder,[id '.mat'])); X=data.X; y=data.y(:)';
n=numel(y); K=max(y); o=gdnmf_v8_config(X,K,'split');
factorial={'semi','fixed_left','fixed_right','fixed_both'};
setup=0;
switch block
case 'joint'
    o=gdnmf_v8_config(X,K);
    names={'pre','start','unsup','semi','shuffled'};
case 'factor'
    o=gdnmf_v8_config(X,K);
    names=[factorial,{'feature','basis','collapsed','shallow','deep'}];
case 'raw'
    o=gdnmf_v8_config(X,K,'raw');
    names={'unsup','semi'};
case 'main'
    names={'pre','start','unsup','semi','shuffled'};
case 'paired'
    names=[factorial,{'collapsed','feature','basis','shallow','deep'}];
case 'coupled'
    o.split_steps=false;
    names=factorial;
case 'sensitivity'
    names={'no_balance','standard','twice'};
case {'cold','control'}
    o=gdnmf_v7_config(X,K); o.momentum=.8;
    o.pre_iter=40; o.right_iter=40;
    names={'unsup','semi'};
case 'graph'
    o=gdnmf_v7_config(X,K);
    timer=tic; P=gdnmf_spectral(X,K,o); setup=toc(timer);
    names={'seed','unsup','semi'};
otherwise
    error('Unknown comparison block.');
end
damping=0; if isfield(o,'damping'), damping=o.damping; end
for seed=seeds
    rng(151000+seed,'twister'); perm=randperm(n); q=ceil(.1*n);
    J=perm(1:q); T=perm(q+1:end);
    rng(181000+seed,'twister'); order=randperm(q);
    o.seed=161000+seed;
    ts=cputime; timer=tic;
    if strcmp(block,'graph'), a=gdnmf_start(X,K,o,'early',P);
    else, a=gdnmf_pretrain(X,o); assert(~a.warm); end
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
        'repeat,acc,nmi,purity,free_acc,free_nmi,free_purity\n']);
    for it=names
        name=it{1}; b=o; cache=a; I=J; L=y(J); fit=0; cpu=0; steps=0; stop='frozen';
        diag=nan(1,12);
        if any(strcmp(name,{'pre','start','unsup','seed'}))
            I=[]; L=[]; b.alpha=0;
        end
        switch name
        case 'pre', H=a.G{2};
        case 'seed', H=P;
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
            case 'collapsed'
                b.left=1; cache.F{1}=(a.F{2}*a.L{1}).^2;
            case {'shallow','deep'}, b.branch=name;
            case 'shuffled', L=L(order);
            case 'no_balance', b.balance_start=false;
            case 'standard', b.balance_start=false; b.split_steps=false;
            case 'twice', b.split_steps=false; b.max_iter=2*b.max_iter;
            end
            ts=cputime; timer=tic;
            [H,m]=gdnmf_paper(X,I,L,K,b,cache);
            fit=toc(timer); cpu=cputime-ts;
            h=m.history;
            assert(all(isfinite(h(:))) && all(diff(h(:,1))<=0));
            assert(all(m.encoder_loss<=h(1:end-1,1)) && all(h(2:end,1)<=m.encoder_loss));
            if any(strcmp(block,{'main','joint'})), assert(isequal(initialH,m.init)); end
            if strcmp(name,'semi'), initial=h(1,:); end
            if any(strcmp(name,{'fixed_left','fixed_right','fixed_both','collapsed'}))
                assert(isequal(initial,h(1,:)),'Mismatched starting objective.');
            end
            steps=numel(m.steps); stop=m.stop;
            acc=nan;
            if ~isempty(I), pred=gdnmf_predict(m,T); acc=mean(pred(:)==reshape(y(T),[],1)); end
            drift=norm(double(H-m.init),'fro')/max(eps,norm(double(m.init),'fro'));
            scale=0; gain=0; reset=nan(1,3);
            if isfield(m,'chain_loss')
                assert(all(m.chain_loss<=h(1:end-1,1)) && all(m.encoder_loss<=m.chain_loss));
                scale=sum(m.chain_steps);
                gain=sum(h(1:end-1,1)-m.chain_loss);
            end
            if any(strcmp(block,{'main','joint'})) && any(strcmp(name,{'unsup','semi'}))
                costs=v8_reset_diagnostic(X,I,L,K,a,m);
                reset=costs(2:4,1)';
            end
            diag=[h(1,1) h(end,:) acc drift sum(m.steps) scale gain reset];
        end
        assert(all(isfinite(H(:))) && all(H(:)>=0));
        timer=tic; [v,r]=gdnmf_evaluate(H,y,K,10,171000+seed,J,96); ev=toc(timer);
        for t=1:10
            fprintf(fid,['%s,%s,%s,%d,%d,%d,%d,%g,%g,%d,%g,%d,%d,%s' repmat(',%.12g',1,18) ...
                 ',%d' repmat(',%.12g',1,6) '\n'],id,block,name,seed,n,K,numel(I),b.alpha,b.decay_rate, ...
                 size(H,1),damping,total,steps,stop,setup,pre,preCPU,fit,cpu,ev,diag,t,r.all(t,:),r.unlabeled(t,:));
        end
        fprintf('%s %s %d %s %.4f %.4f %.4f fit %.2f\n',id,block,seed,name,v,fit);
        if exist('OCTAVE_VERSION','builtin'), fflush(fid); fflush(stdout); end
    end
    clear file
end
end
