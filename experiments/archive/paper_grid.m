function paper_grid(id,folder,out,seed)
%PAPER_GRID Parameter sensitivity on the published grid (one label split).
% Score every setting. No tuning on ground truth or automatic model choice.
% Within each decay rate reuse the same label-free two-layer factors.
if nargin<1, id='Y'; end
if nargin<2, folder='data'; end
if nargin<3, out='paper_grid'; end
if nargin<4, seed=1; end
if ~exist(out,'dir'), mkdir(out); end
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
d=load(fullfile(folder,[id '.mat'])); X=d.X; y=d.y; K=max(y);
rng(151000+seed,'twister'); p=randperm(numel(y)); J=p(1:ceil(.1*numel(y)));
fid=fopen(fullfile(out,sprintf('%s_grid_%d.csv',id,seed)),'w'); assert(fid>=0);
closeFile=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['dataset,seed,decay,alpha,rank,q,pre_s,fit_s,steps,stop,loss0,loss1,' ...
    'repeat,acc,nmi,purity,free_acc,free_nmi,free_purity\n']);
for decay=(3:7)/10
    o=gdnmf_paper_config(); o.seed=161000+seed; o.decay_rate=decay;
    timer=tic; a=gdnmf_pretrain(X,o); pre_s=toc(timer);
    for alpha=[0 10.^(-3:2)]
        o.alpha=alpha; I=J; if alpha==0, I=[]; end
        timer=tic; [H,m]=gdnmf_paper(X,I,y(I),K,o,a); dur=toc(timer);
        assert(all(isfinite(m.history(:))) && all(diff(m.history(:,1))<=0));
        [score,detail]=gdnmf_evaluate(H,y,K,10,171000+seed,J,96);
        for t=1:10
            fprintf(fid,['%s,%d,%.1f,%.6g,%d,%d,%.12g,%.12g,%d,%s,%.12g,%.12g,%d' ...
                repmat(',%.12g',1,6) '\n'],id,seed,decay,alpha,size(H,1),numel(I), ...
                pre_s,dur,numel(m.steps),m.stop,m.history(1,1),m.history(end,1), ...
                t,detail.all(t,:),detail.unlabeled(t,:));
        end
        fprintf('%s r=%.1f alpha=%g  %.4f %.4f %.4f\n',id,decay,alpha,score);
        if exist('OCTAVE_VERSION','builtin'), fflush(fid); fflush(stdout); end
    end
end
end
