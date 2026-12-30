function paper_suite(id,study,folder,out,seeds,saved)
%PAPER_SUITE Score actual final-layer codes with ten k-means++ restarts.
% saved optionally holds a trusted cache for this exact input and seed.
if nargin<3, folder='data'; end
if nargin<4, out='paper_runs'; end
if nargin<5
    if any(strcmp(study,{'warm','alpha_demo','warm_raw'})), seeds=1:3; else, seeds=1; end
end
if nargin<6, saved=[]; end
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
s=load(fullfile(folder,[id '.mat'])); K=max(s.y); counts=K;
rates=10;
switch study
case 'paper'
    models={'pre','unsup','semi'};
case 'structure'
    models={'semi','basis','feature','shallow','deep','d1','d3','d4','d5','unsup','layer1'};
case 'subset'
    assert(strcmp(id,'P27')); counts=10:10:60; rng(150071,'twister'); order=randperm(K);
    models={'semi','shallow','deep'};
case {'warm','warm_raw'}
    models={'seed','pre','unsup','semi'};
case 'warm_check'
    models={'basis','feature','shallow','deep','unsup','layer1'};
case 'alpha_demo'
    models={'semi'};
case {'scale','raw_short'}
    models={'pre','unsup','semi'};
case {'ratios','warm_ratios'}
    assert(strcmp(id,'P27')); rates=10:10:40; models={'semi'};
otherwise
    error('Unknown study.');
end
if ~exist(out,'dir'), mkdir(out); end
fid=fopen(fullfile(out,[id '_' study '.csv']),'w'); assert(fid>=0);
closeFile=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['dataset,study,model,seed,classes,n,budget,q,alpha,decay,left,right,rank,pre_cap,fit_cap,' ...
    'pre_steps,fit_steps,stop,init_s,pre_s,fit_s,eval_s,loss0,loss1,recon0,recon1,super0,super1,' ...
    'repeat,acc,nmi,purity,free_acc,free_nmi,free_purity\n']);
for k=counts
    X=s.X; y=s.y;
    if strcmp(study,'subset')
        [keep,group]=ismember(y,order(1:k)); y=group(keep); X=X(:,keep);
    end
    n=numel(y);
    for seed=seeds
        rng(151000+seed,'twister'); p=randperm(n);
        o=gdnmf_paper_config(); o.seed=161000+seed; po=o;
        init_s=0; Hseed=[]; A=X;
        if any(strcmp(study,{'paper','structure','ratios'}))
            % Generate the longest chains once and pair their prefixes.
            po.left=5; po.right=5;
            if ~strcmp(study,'paper'), o.max_iter=12; end
        elseif strcmp(study,'subset')
            po.pre_iter=40; o.max_iter=12;
        else
            if ~any(strcmp(study,{'warm_raw','raw_short'})) && any(strcmp(id,{'AR','Y'})), o.decay_rate=.5; end
            o.pre_iter=8; o.max_iter=8;
            if strcmp(study,'alpha_demo'), o.alpha=.1; end
            po=o;
            timer=tic;
            if ~any(strcmp(study,{'scale','raw_short'})), Hseed=paper_seed(X,k,id,o); end
            if ~any(strcmp(study,{'warm_raw','raw_short'}))
                A=bsxfun(@rdivide,X,max(sum(X,1),1e-12)); A=A/max(A(:));
            end
            init_s=toc(timer);
        end
        if isempty(saved)
            timer=tic; a=gdnmf_pretrain(A,po,Hseed); pre_s=toc(timer);
        else
            assert(isempty(Hseed) && any(strcmp(study,{'paper','structure','ratios'})));
            a=saved.a; pre_s=saved.dur;
            assert(isequal(a.opts,po) && ~a.warm && isequal(a.input,A));
        end
        o.pre_iter=po.pre_iter;
        if strcmp(study,'warm_check')
            % A one-layer right chain gets its own seed at the true width.
            % Never compare a warm full model with a random one-sided model.
            one=po; one.right=1;
            timer=tic; initial=paper_seed(X,k,id,one); first_s=toc(timer);
            timer=tic; first=gdnmf_pretrain(A,one,initial); one_s=toc(timer);
        end
        for rate=rates
            J=p(1:ceil(n*rate/100));
            for v=1:numel(models)
                model=models{v}; b=o; idx=J; cap=o.max_iter; stop='frozen';
                fit_s=0; steps=0; losses=nan(1,6);
                switch model
                case {'seed','pre','unsup','layer1'}, idx=[]; b.alpha=0;
                case 'basis', b.right=1;
                case 'feature', b.left=1;
                case {'deep','shallow'}, b.branch=model;
                case {'d1','d3','d4','d5'}, b.left=str2double(model(2)); b.right=b.left;
                end
                cache=a; prep=pre_s; setup=init_s;
                if strcmp(study,'warm_check') && strcmp(model,'basis')
                    cache=first; prep=one_s; setup=first_s;
                end
                if strcmp(model,'seed')
                    H=Hseed; cap=0;
                elseif strcmp(model,'pre')
                    H=a.G{b.right}; cap=0;
                else
                    if ~strcmp(model,'layer1')
                        timer=tic; [H,m]=gdnmf_paper(A,idx,y(idx),k,b,cache); fit_s=toc(timer);
                    else
                        % This row scores the previous unsupervised fit.
                        assert(isempty(m.idx)); H=m.G1;
                    end
                    assert(all(diff(m.history(:,1))<=0) && all(isfinite(m.history(:))));
                    steps=numel(m.steps); stop=m.stop; losses=reshape(m.history([1 end],:),1,6);
                end
                assert(all(isfinite(H(:))) && all(H(:)>=0));
                timer=tic; [sc,r]=gdnmf_evaluate(H,y,k,10,171000+seed,J,96); eval_s=toc(timer);
                for t=1:10
                    fprintf(fid,['%s,%s,%s,%d,%d,%d,%d,%d,%.9g,%.9g,%d,%d,%d,%d,%d,%d,%d,%s,' ...
                        repmat('%.12g,',1,10) '%d' repmat(',%.12g',1,6) '\n'], ...
                        id,study,model,seed,k,n,rate,numel(idx),b.alpha,b.decay_rate,b.left,b.right,size(H,1), ...
                        po.pre_iter,cap,sum(cellfun(@numel,cache.trace)),steps,stop,setup,prep,fit_s,eval_s, ...
                        losses,t,r.all(t,:),r.unlabeled(t,:));
                end
                fprintf('%s %s %s %d c%d q%d %.4f %.4f %.4f %d %.2fs\n',id,study,model,seed,k,rate,sc,steps,fit_s);
                if exist('OCTAVE_VERSION','builtin'), fflush(fid); fflush(stdout); end
            end
        end
    end
end
end
