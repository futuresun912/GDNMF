function v10_sensitivity(id,folder,out,seeds)
%V10_SENSITIVITY Isolate the higher label weight and start contraction.
% Only two benchmark matrices activate the Gaussian transfer rule.
if nargin<2, folder='data'; end
if nargin<3, out='v10_sensitivity'; end
if nargin<4, seeds=201:206; end
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
if ~exist(out,'dir'), mkdir(out); end
s=load(fullfile(folder,[id '.mat'])); X=s.X; y=s.y(:)';
n=size(X,2); K=max(y);
o=gdnmf_v10_config(X,K);
assert(isfield(o,'transfer_scale') && o.alpha==100);
names={'alpha10'};
if o.contract_start, names=[names,{'uncontracted','uncontracted_unsup'}]; end
fid=fopen(fullfile(out,[id '.csv']),'w');
assert(fid>=0); guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'dataset,seed,model,alpha,q,contract,initial,loss,repeat,acc,nmi,purity,free_acc,free_nmi,free_purity\n');
for seed=seeds
    rng(151000+seed,'twister'); perm=randperm(n); J=perm(1:ceil(.1*n));
    o.seed=161000+seed; a=gdnmf_pretrain(X,o);
    for item=names
        name=item{1}; b=o; I=J;
        if strcmp(name,'alpha10')
            b.alpha=10;
        else
            b.contract_start=false; b.balance_start=true;
            if strcmp(name,'uncontracted_unsup'), b.alpha=0; I=[]; end
        end
        [H,m]=gdnmf_paper(X,I,y(I),K,b,a);
        assert(all(diff(m.history(:,1))<=0));
        [~,r]=gdnmf_evaluate(H,y,K,10,171000+seed,J,96);
        for t=1:10
            fprintf(fid,['%s,%d,%s,%g,%d,%d,%.12g,%.12g,%d' repmat(',%.12g',1,6) '\n'], ...
                id,seed,name,b.alpha,numel(I),b.contract_start,m.history(1,1), ...
                m.history(end,1),t,r.all(t,:),r.unlabeled(t,:));
        end
    end
    if exist('OCTAVE_VERSION','builtin'), fflush(fid); end
end
end
