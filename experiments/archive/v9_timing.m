function v9_timing(id,folder,out,seeds)
%V9_TIMING Alternate V8 and V9 using the same V9 pretraining state.
% This times refinement only. The first pair warms up both paths.
if nargin<2, folder='data'; end
if nargin<3, out='v9_timing'; end
if nargin<4, seeds=181:186; end
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
if ~exist(out,'dir'), mkdir(out); end
s=load(fullfile(folder,[id '.mat'])); X=s.X; y=s.y(:)';
n=size(X,2); K=max(y);
fid=fopen(fullfile(out,[id '.csv']),'w');
assert(fid>=0); guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'dataset,seed,version,order,initial,loss,cpu,wall,extra_cpu,polished\n');
for t=0:numel(seeds)
    seed=seeds(max(1,t));
    rng(151000+seed,'twister'); perm=randperm(n); J=perm(1:ceil(.1*n));
    o=gdnmf_v9_config(X,K); o.seed=161000+seed;
    a=gdnmf_pretrain(X,o);
    v=gdnmf_v8_config(X,K); v.decay_rate=o.decay_rate; v.seed=o.seed;
    options={v,o};
    for j=1:2
        k=j; if mod(t,2)==0, k=3-j; end
        b=options{k};
        start=cputime; timer=tic;
        [~,m]=gdnmf_paper(X,J,y(J),K,b,a);
        wall=toc(timer); cpu=cputime-start;
        start=cputime;
        [~,q]=gdnmf_polish_decoder(X,m);
        extra=cputime-start;
        if j==1, initial=m.history(1,:); end
        assert(isequal(m.history(1,:),initial));
        if t>0
            fprintf(fid,'%s,%d,%d,%d,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g\n', ...
                id,seed,k+7,j,initial(1),m.history(end,1),cpu,wall,extra,q.loss);
        end
        clear m
    end
    if exist('OCTAVE_VERSION','builtin'), fflush(fid); end
end
end
