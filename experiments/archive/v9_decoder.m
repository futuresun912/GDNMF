function v9_decoder(id,folder,out,seeds)
%V9_DECODER Repeat the V9 fit and measure the optional W-only update.
if nargin<2, folder='data'; end
if nargin<3, out='v9_decoder'; end
if nargin<4, seeds=181:186; end
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
if ~exist(out,'dir'), mkdir(out); end
s=load(fullfile(folder,[id '.mat'])); X=s.X; y=s.y(:)';
n=size(X,2); K=max(y);
fid=fopen(fullfile(out,[id '.csv']),'w');
assert(fid>=0); guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'dataset,seed,base,polished,pre_cpu,fit_cpu,polish_cpu,first_rec_norm,first_sup_norm,fallbacks\n');
for seed=seeds
    rng(151000+seed,'twister'); perm=randperm(n); J=perm(1:ceil(.1*n));
    o=gdnmf_v9_config(X,K); o.seed=161000+seed;
    t=cputime; a=gdnmf_pretrain(X,o); pre=cputime-t;
    t=cputime; [H,m]=gdnmf_paper(X,J,y(J),K,o,a); fit=cputime-t;
    t=cputime; [W,q]=gdnmf_polish_decoder(X,m); extra=cputime-t;
    assert(q.loss<=m.history(end,1)*(1+1e-10) && isequal(H,m.params.H));
    assert(all(isfinite(W(:))) && all(W(:)>=0));
    fprintf(fid,'%s,%d,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%d\n', ...
        id,seed,m.history(end,1),q.loss,pre,fit,extra,m.gradient_stats(1,1:2),sum(m.gradient_stats(:,3)));
    fprintf('%s %d before %.4f after %.4f\n',id,seed,m.history(end,1),q.loss);
    if exist('OCTAVE_VERSION','builtin'), fflush(fid); fflush(stdout); end
end
end
