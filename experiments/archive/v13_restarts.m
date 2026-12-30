function v13_restarts(folder,out)
%V13_RESTARTS Small-sample diagnostic on Yale, separate from main results.
% The main masks are exploratory here. Use 301:312 for a fresh comparison.
if nargin<1, folder='data'; end
if nargin<2, out='restarts'; end
if ~exist(out,'dir'), mkdir(out); end
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
s=load(fullfile(folder,'Y.mat')); X=s.X; y=s.y(:)'; K=max(y);
o=gdnmf_v13_config(X,K); n=numel(y);
fid=fopen(fullfile(out,'Y.csv'),'w'); assert(fid>=0);
file=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['seed,model,q,classes_seen,selected,start1,start2,start3,loss1,loss2,loss3,' ...
    'loss,cpu,wall,repeat,acc,nmi,purity,free_acc,free_nmi,free_purity\n']);
for i=[281:286 301:312]
    o.seed=161000+i;
    rng(151000+i,'twister'); perm=randperm(n); J=perm(1:ceil(.1*n)); L=y(J);
    for count=[1 3]
        ts=cputime; timer=tic;
        [H,m,info]=gdnmf_restarts(X,J,L,K,o,count);
        wall=toc(timer); cpu=cputime-ts;
        [~,r]=gdnmf_evaluate(H,y,K,10,171000+i,J,96);
        if count==1
            label='single'; first=m.history(end,1); keep=H;
        else
            label='triple'; assert(first==info.losses(1));
            if info.winner==1, assert(isequal(keep,H)); end
        end
        seeds=nan(1,3); losses=seeds;
        seeds(1:count)=info.seeds; losses(1:count)=info.losses;
        for j=1:10
            fprintf(fid,['%d,%s,%d,%d,%d' repmat(',%.12g',1,9) ',%d' repmat(',%.12g',1,6) '\n'],...
                i,label,numel(J),numel(unique(L)),info.winner,seeds,losses,m.history(end,1),...
                cpu,wall,j,r.all(j,:),r.unlabeled(j,:));
        end
    end
    if exist('OCTAVE_VERSION','builtin'), fflush(fid); end
end
end
