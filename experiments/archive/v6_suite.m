function v6_suite(id,folder,out,seeds,study)
%V6_SUITE Compare solvers on identical pretraining, masks and scoring draws.
% All masks are random ceilings of ten percent. A randomized-label control
% permutes only the observed targets, preserving their class histogram.
if nargin<2, folder='data'; end
if nargin<3, out='v6_runs'; end
if nargin<4, seeds=11:13; end
if nargin<5, study='warm'; end
if ~exist(out,'dir'), mkdir(out); end
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
data=load(fullfile(folder,[id '.mat'])); X=data.X; y=data.y(:)'; K=max(y); n=numel(y);
v=gdnmf_v6_config('full');
architectures=any(strcmp(id,{'Y','P27','O'}));
H0=[]; H1=[]; setup=0; altsetup=0;
switch study
case {'warm','ablate'}
    assert(~strcmp(study,'ablate') || architectures);
    models={'seed','pre','old','matched','full','strong','shuffled','old_free','free'};
    timer=tic; H0=paper_seed(X,K,id,v); setup=toc(timer);
    if architectures
        if strcmp(study,'ablate')
            v=gdnmf_v6_config('fast');
            models={'fast','fast_free'};
        end
        models=[models {'basis','feature','shallow','deep','layer1'}];
        one=v; one.right=1;
        timer=tic; H1=paper_seed(X,K,id,one); altsetup=toc(timer);
    end
case 'speed'
    models={'matched','full','fast','fast_free'};
    timer=tic; H0=paper_seed(X,K,id,v); setup=toc(timer);
case 'width'
    % Smallest decay on the paper grid giving at least K output rows.
    v=gdnmf_v6_config('full',X,K);
    models={'seed','pre','matched','full','free','shuffled','fast','fast_free'};
    timer=tic; H0=paper_seed(X,K,id,v); setup=toc(timer);
case 'confirm'
    % New masks after choosing the short profile. Keep r=.3 on all data.
    models={'old','matched','fast','fast_free','fast_shuffled'};
    timer=tic; H0=paper_seed(X,K,id,v); setup=toc(timer);
case 'random'
    models={'pre','matched','full','old_free','free'};
    v.pre_iter=80;
otherwise
    error('Unknown study.');
end
for seed=seeds
    rng(151000+seed,'twister'); p=randperm(n); q=ceil(.1*n);
    J=p(1:q); test=p(q+1:end);
    rng(181000+seed,'twister'); flip=randperm(q);
    v.seed=161000+seed;
    timer=tic; a=gdnmf_pretrain(X,v,H0); pt=toc(timer);
    if any(strcmp(models,'basis'))
        one.seed=v.seed;
        timer=tic; a1=gdnmf_pretrain(X,one,H1); altpt=toc(timer);
    end
    path=fullfile(out,sprintf('%s_%s_%02d.csv',id,study,seed));
    fid=fopen(path,'w'); assert(fid>=0); closeFile=onCleanup(@()fclose(fid));
    fprintf(fid,['dataset,study,seed,model,classes,n,q,alpha,rank,pre_steps,steps,stop,' ...
        'init_s,pre_s,fit_s,fit_cpu,eval_s,loss0,loss,rec,super,drift,head_acc,head_mse,' ...
        'repeat,acc,nmi,purity,free_acc,free_nmi,free_purity\n']);
    % Reverse the paired order across seeds to reduce timing bias.
    order=models;
    if mod(seed,2)==0 && any(strcmp(models,'full'))
        j=find(strcmp(order,'matched')); k=find(strcmp(order,'full'));
        order([j k])=order([k j]);
    end
    if strcmp(study,'confirm')
        order(1:3)=circshift(models(1:3),[0 mod(seed,3)]);
    end
    if strcmp(study,'speed')
        % Cycle the three supervised methods through all timing positions.
        order(1:3)=circshift(models(1:3),[0 mod(seed,3)]);
        if seed==seeds(1)
            warm=v; warm.max_iter=1;
            gdnmf_paper(X,J,y(J),K,warm,a);
        end
    end
    for name=order
        model=name{1}; b=v; cache=a; I=J; labels=y(I); init_s=setup; pre_s=pt;
        steps=0; stop='frozen'; fit_s=0; cpu=0; losses=nan(1,4);
        drift=nan; head=nan; mse=nan;
        if any(strcmp(model,{'matched','old','old_free'}))
            b.calibrate=false; b.safeguard=false; b.accurate=false;
        end
        if any(strcmp(model,{'fast','fast_free','fast_shuffled'}))
            b.max_iter=4; b.readout_steps=2;
        end
        switch model
        case {'seed','pre','free','fast_free','old_free','layer1'}
            I=[]; labels=[]; b.alpha=0;
        case {'old','strong'}, b.alpha=100;
        case {'shuffled','fast_shuffled'}, labels=labels(flip);
        case 'basis', b.right=1; cache=a1; pre_s=altpt; init_s=altsetup;
        case 'feature', b.left=1;
        case {'shallow','deep'}, b.branch=model;
        end
        if strcmp(model,'seed')
            H=H0;
        elseif strcmp(model,'pre')
            H=a.G{2};
        elseif strcmp(model,'layer1')
            H=first;
        else
            start=cputime; timer=tic;
            [H,m]=gdnmf_paper(X,I,labels,K,b,cache);
            fit_s=toc(timer); cpu=cputime-start;
            if any(strcmp(model,{'free','fast_free'})), first=m.G1; end
            assert(all(isfinite(m.history(:))) && all(diff(m.history(:,1))<=0));
            if b.safeguard
                assert(all(m.encoder_loss<=m.history(1:end-1,1)));
                assert(all(m.history(2:end,1)<=m.encoder_loss));
            end
            steps=numel(m.steps); stop=m.stop;
            % Independent double reconstruction for comparing V5 and V6.
            [rec,sup]=check_loss(m,X,I,labels,K);
            losses=[m.history(1,1),rec+sup,rec,sup];
            drift=norm(double(H-m.init),'fro')/max(norm(double(m.init),'fro'),eps);
            if ~isempty(I)
                [pred,sc]=gdnmf_predict(m,test);
                head=mean(pred==y(test));
                truth=full(sparse(y(test),1:numel(test),1,K,numel(test)));
                mse=norm(double(sc)-truth,'fro')^2/numel(test);
            end
        end
        assert(all(isfinite(H(:))) && all(H(:)>=0));
        timer=tic; [scores,detail]=gdnmf_evaluate(H,y,K,10,171000+seed,J,96,true); ev=toc(timer);
        for t=1:10
            fprintf(fid,['%s,%s,%d,%s,%d,%d,%d,%g,%d,%d,%d,%s' repmat(',%.12g',1,12) ...
                ',%d' repmat(',%.12g',1,6) '\n'],id,study,seed,model,K,n,numel(I),b.alpha, ...
                size(H,1),sum(cellfun(@numel,cache.trace)),steps,stop,init_s,pre_s,fit_s,cpu,ev, ...
                losses,drift,head,mse,t,detail.all(t,:),detail.unlabeled(t,:));
        end
        fprintf('%s %s %d %s %.4f %.4f %.4f pred %.4f loss %.4g fit %.2fs\n', ...
            id,study,seed,model,scores,head,losses(2),fit_s);
        if exist('OCTAVE_VERSION','builtin'), fflush(fid); fflush(stdout); end
    end
    clear closeFile
end
end

function [rec,sup]=check_loss(m,X,idx,labels,K)
P=m.params; H=double(P.H); I=m.idx; G=H;
map=zeros(1,size(X,2)); map(idx)=labels;
E=-double(X); B=zeros(K,numel(I));
if ~isempty(I), B=-full(sparse(map(I),1:numel(I),1,K,numel(I))); end
if ~strcmp(P.branch,'shallow')
    F=double(P.F);
    for j=numel(P.L):-1:1, F=(F*double(P.L{j})).^2; end
    for j=numel(P.R):-1:1, G=(double(P.R{j})*G).^2; end
    E=E+F*double(P.S)*G;
    if ~isempty(I), B=B+double(P.U)*G(:,I); end
end
if ~strcmp(P.branch,'deep')
    E=E+double(P.W)*H;
    if ~isempty(I), B=B+double(P.V)*H(:,I); end
end
rec=.5*norm(E,'fro')^2;
sup=.5*m.opts.alpha*norm(B,'fro')^2;
assert(isfinite(rec+sup));
end
