function long_control(name,data,out)
%LONG_CONTROL Check the effect of increasing the random-start budget.
if nargin<2, data='data'; end
if nargin<3, out='runs'; end
if ~exist(out,'dir'), mkdir(out); end
s=load(fullfile(data,[name '.mat']));
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
rng(31001,'twister'); n=numel(s.y); p=randperm(n); K=max(s.y);
o=preset(name); o.seed=41001; o.init='random'; o.pre_iter=100; o.max_iter=60;
fid=fopen(fullfile(out,[name '_long.csv']),'w'); assert(fid>=0);
cleaner=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'dataset,q,seed,repeat,acc,nmi,purity,initial,final,steps,fit_s\n');
for ratio=[0 .1]
    idx=p(1:ceil(n*ratio)); t=tic;
    [H,m]=gdnmf_fit(s.X,idx,s.y(idx),K,o); elapsed=toc(t);
    [sc,d]=gdnmf_evaluate(H,s.y,K,10,51001,idx);
    for j=1:10
        fprintf(fid,'%s,%d,1,%d,%.12g,%.12g,%.12g,%.12g,%.12g,%d,%.9g\n', ...
           name,numel(idx),j,d.all(j,:),m.history(1,1),m.history(end,1),numel(m.steps),elapsed);
    end
    fprintf('%s %.1f %.4f %.4f %.4f %.2f\n',name,ratio,sc,elapsed);
    if exist('OCTAVE_VERSION','builtin'), fflush(fid); fflush(stdout); end
end
end
