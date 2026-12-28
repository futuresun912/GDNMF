function v10_timing(id,folder,out,seeds)
%V10_TIMING Alternate complete V9 control and V10 joint runs on paired seeds.
% Warm up both paths once. Each version shares one pretraining across its
% unsupervised and semi-supervised fits. Exclude diagnostics and clustering.
if nargin<2, folder='data'; end
if nargin<3, out='v10_timing'; end
if nargin<4, seeds=201:206; end
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
if ~exist(out,'dir'), mkdir(out); end
s=load(fullfile(folder,[id '.mat'])); X=s.X; y=s.y(:)';
n=size(X,2); K=max(y);
options={gdnmf_v9_config(X,K),gdnmf_v10_config(X,K)};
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
        for name={'unsup','semi'}
            b=o; I=J; L=y(J);
            if strcmp(name{1},'unsup'), b.alpha=0; I=[]; L=[]; end
            start=cputime; timer=tic;
            [~,m]=gdnmf_paper(X,I,L,K,b,a);
            fit=toc(timer); fitCPU=cputime-start;
            if t>0
                fprintf(fid,'%s,%d,%d,%d,%s,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g\n', ...
                    id,seed,k+8,j,name{1},m.history(1,1),m.history(end,1),preCPU,pre,fitCPU,fit);
            end
            clear m
        end
        clear a
    end
    if exist('OCTAVE_VERSION','builtin'), fflush(fid); end
end
end
