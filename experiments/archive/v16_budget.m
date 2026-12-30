function v16_budget(id,folder,out,seeds,alternative)
%V16_BUDGET Paired timing and quality for the two large residual filters.
% Pretraining and k-means are outside the measured refinement region.
if nargin<2, folder='data'; end
if nargin<3, out='budget'; end
if nargin<4, seeds=621:622; end
if nargin<5, alternative='bounded'; end
assert(any(strcmp(alternative,{'bounded','stationary'})));
assert(any(strcmp(id,{'C','O'})));
if ~exist(out,'dir'), mkdir(out); end
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
s=load(fullfile(folder,[id '.mat'])); X=s.X; y=s.y(:)'; n=numel(y); K=max(y);
names={'joint',alternative};
for seed=seeds
    rng(151000+seed,'twister'); perm=randperm(n); I=perm(1:ceil(.1*n));
    o=gdnmf_v16_config(X,K); o.seed=161000+seed;
    a=gdnmf_pretrain(X,o);
    order=1:2; if mod(seed,2)==0, order=fliplr(order); end
    fid=fopen(fullfile(out,sprintf('%s_%d.csv',id,seed)),'w'); assert(fid>=0);
    closer=onCleanup(@()fclose(fid)); %#ok<NASGU>
    fprintf(fid,'dataset,seed,profile,position,refs,fit_cpu,fit_s,initial,loss,repeat,acc,nmi,purity,free_acc,free_nmi,free_purity\n');
    for pos=1:2
        b=gdnmf_v16_config(X,K,names{order(pos)}); b.seed=o.seed;
        refs=n; if isfield(b,'filter_limit'), refs=min(n,b.filter_limit); end
        ts=cputime; timer=tic;
        [H,m]=gdnmf_paper(X,I,y(I),K,b,a);
        wall=toc(timer); cpu=cputime-ts;
        assert(all(diff(m.history(:,1))<=0) && numel(m.steps)==3);
        [~,v]=gdnmf_evaluate(H,y,K,10,171000+seed,I,96);
        for j=1:10
            fprintf(fid,['%s,%d,%s,%d,%d,%.12g,%.12g,%.12g,%.12g,%d' repmat(',%.12g',1,6) '\n'], ...
                id,seed,names{order(pos)},pos,refs,cpu,wall,m.history(1,1),m.history(end,1),j,v.all(j,:),v.unlabeled(j,:));
        end
    end
    clear closer
end
end
