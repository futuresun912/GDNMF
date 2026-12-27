function paired_v2(id,part,folder,out,seeds)
%PAIRED_V2 Isolate initialization, objective, architecture and label effects.
if nargin<3,folder='data';end
if nargin<4,out='paired_runs';end
if nargin<5
    switch part
    case 'main', seeds=1:5;
    case {'depth','ratio','subset'}, seeds=1:2;
    case 'prototype', seeds=1:3;
    otherwise, seeds=1:3;
    end
end
if ~exist(out,'dir'),mkdir(out);end
s=load(fullfile(folder,[id '.mat'])); n=numel(s.y); K=max(s.y);
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
switch part
case 'main'
    models={'unsup','soft','warm0','warm10'};
case 'control'
    models={'objective_only','diffusion_only','tied'};
case 'plain'
    models={'soft','basis','feature','linear','deep','tied','warm0'};
case 'hierarchy'
    models={'unsup_layer1'};
case 'ablation'
    models={'basis','feature','linear','deep','layer1'};
case 'depth'
    models={'d1','d2','d3','d4','d5'};
case 'ratio'
    models={'soft','tied'};
case 'subset'
    models={'soft','linear','deep'};
case 'prototype'
    models={'prototype0','prototype10'};
otherwise
    error('Unknown experiment.');
end
fid=fopen(fullfile(out,[id '_' part '.csv']),'w'); assert(fid>=0);
closeFile=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['data,part,model,classes,n,observed,seed,rank,graph_s,warm_s,fit_s,eval_s,steps,loss0,loss1,' ...
    'reconstruction,supervision,repeat,acc,nmi,purity,free_acc,free_nmi,free_purity\n']);
counts=K; ratios=.1;
if strcmp(part,'ratio'), ratios=.1:.1:.4; end
if strcmp(part,'subset'), counts=10:10:60; assert(K>=max(counts)); end
for k=counts
    X=s.X; y=s.y;
    if k<K
        rng(1701,'twister'); order=randperm(K);
        [mask,v]=ismember(s.y,order(1:k)); X=s.X(:,mask); y=v(mask);
    end
    n=numel(y); o=gdnmf_config(X,k,id);
    graph_s=0;
    if ~any(strcmp(part,{'prototype','plain'}))
        timer=tic; cc=gdnmf_graph(X,k,o); graph_s=toc(timer);
    end
    for seed=seeds
        rng(61000+seed,'twister'); p=randperm(n); o.seed=71000+seed;
        if strcmp(part,'plain')
            % A weak, common graph-free start before any deep transformation.
            pr=preset(id); pr.init='prototype'; pr.seed=o.seed; pr.branch='shallow';
            pr.max_iter=0; pr.pre_iter=1;
            timer=tic; start=gdnmf_fit(X,[],[],k,pr); init_s=toc(timer);
            o.alpha=100; o.rate=2; o.max_iter=12;
        end
        for ratio=ratios
            J=p(1:ceil(n*ratio));
            for j=1:numel(models)
                model=models{j}; cfg=o; idx=J; guide=J; layer1=false;
                switch model
                case {'unsup','warm0','prototype0'}, idx=[]; guide=[];
                case 'unsup_layer1', idx=[]; guide=[]; layer1=true;
                case 'objective_only', guide=[];
                case 'diffusion_only', idx=[];
                case 'tied', cfg.tie=true;
                case 'basis', cfg.right=1;
                case 'feature', cfg.left=1;
                case 'linear', cfg.branch='shallow';
                case 'deep', cfg.branch='deep';
                case 'layer1', layer1=true;
                end
                if strcmp(part,'depth')
                    cfg.left=j; cfg.right=j; cfg.alpha=100;
                end
                warm_s=0; fit_s=0; steps=0; losses=nan(1,4);
                if strcmp(part,'prototype')
                    pr=preset(id); pr.init='prototype'; pr.patience=3; pr.seed=o.seed;
                    timer=tic; [H,m]=gdnmf_fit(X,idx,y(idx),k,pr); fit_s=toc(timer);
                else
                    if strcmp(part,'plain')
                        H=start; warm_s=init_s;
                    else
                        timer=tic; H=gdnmf_warm(cc,guide,y(guide),cfg); warm_s=toc(timer);
                    end
                    if ~strncmp(model,'warm',4)
                        timer=tic; [H,m]=gdnmf_refine(X,H,idx,y(idx),k,cfg); fit_s=toc(timer);
                        if layer1, H=m.G1; end
                    end
                end
                if ~strncmp(model,'warm',4)
                    assert(all(diff(m.history(:,1))<=0) && all(isfinite(H(:))) && all(H(:)>=0));
                    losses=[m.history(1,1) m.history(end,:)]; steps=size(m.history,1)-1;
                    clear m
                end
                % Same excluded columns for all models, even the two label-free controls.
                timer=tic; [sc,d]=gdnmf_evaluate(H,y,k,10,81000+seed,J); ev=toc(timer);
                for t=1:10
                    fprintf(fid,['%s,%s,%s,%d,%d,%d,%d,%d,%.9g,%.9g,%.9g,%.9g,%d,' ...
                        '%.12g,%.12g,%.12g,%.12g,%d' repmat(',%.12g',1,6) '\n'], ...
                        id,part,model,k,n,numel(J),seed,size(H,1),graph_s,warm_s,fit_s,ev,steps,losses,t,d.all(t,:),d.unlabeled(t,:));
                end
                fprintf('%s %s %d %d %d %.4f %.4f %.4f free=%.4f fit=%.2f eval=%.2f\n', ...
                    id,model,k,seed,numel(J),sc,mean(d.unlabeled(:,1)),fit_s,ev);
                if exist('OCTAVE_VERSION','builtin'), fflush(fid); fflush(stdout); end
            end
        end
    end
end
end
