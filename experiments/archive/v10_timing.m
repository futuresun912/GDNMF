function v10_timing(id,folder,out,seeds,version)
%V10_TIMING Compare adjacent solver versions on paired seeds (default 9 and 10).
% Warm up both paths once. Each version shares one pretraining across its
% unsupervised and semi-supervised fits. Exclude diagnostics and clustering.
if nargin<5, version=10; end
assert(isscalar(version) && any(version==[10 11 12]));
if nargin<2, folder='data'; end
if nargin<3, out='v10_timing'; end
if nargin<4, seeds=201:206; end
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
if ~exist(out,'dir'), mkdir(out); end
s=load(fullfile(folder,[id '.mat'])); X=s.X; y=s.y(:)';
n=size(X,2); K=max(y);
if version==12
    options={gdnmf_v11_config(X,K),gdnmf_v12_config(X,K)};
elseif version==11
    options={gdnmf_v10_config(X,K),gdnmf_v11_config(X,K)};
else
    options={gdnmf_v9_config(X,K),gdnmf_v10_config(X,K)};
end
fid=fopen(fullfile(out,[id '.csv']),'w');
assert(fid>=0); guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'dataset,seed,version,order,model,initial,loss,pre_cpu,pre_s,fit_cpu,fit_s\n');
for t=0:numel(seeds)
    seed=seeds(max(1,t));
    rng(151000+seed,'twister'); perm=randperm(n); J=perm(1:ceil(.1*n));
    for j=1:2
        k=j; if mod(t,2)==0, k=3-j; end
        o=options{k}; o.seed=161000+seed;
        start=cputime; timer=tic;
        a=gdnmf_pretrain(X,o);
        pre=toc(timer); preCPU=cputime-start;
        assert(~a.warm);
        names={'unsup','semi'};
        if version>=11 && k==2
            % Charge the same pretraining to both budgets. Reverse which
            % refinement is measured first on alternate paired trials.
            short={'short_unsup','short_semi'};
            if mod(t,2)==0, names=[short names]; else, names=[names short]; end
        end
        for name=names
            b=o; I=J; L=y(J);
            if strncmp(name{1},'short_',6), b.max_iter=2; end
            if any(strcmp(name{1},{'unsup','short_unsup'})), b.alpha=0; I=[]; L=[]; end
            start=cputime; timer=tic;
            [~,m]=gdnmf_paper(X,I,L,K,b,a);
            fit=toc(timer); fitCPU=cputime-start;
            if t>0
                fprintf(fid,'%s,%d,%d,%d,%s,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g\n', ...
                    id,seed,k+version-2,j,name{1},m.history(1,1),m.history(end,1),preCPU,pre,fitCPU,fit);
            end
            clear m
        end
        clear a
    end
    if exist('OCTAVE_VERSION','builtin'), fflush(fid); end
end
end
