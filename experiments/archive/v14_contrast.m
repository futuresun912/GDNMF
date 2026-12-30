function v14_contrast(folder,out,seeds)
%V14_CONTRAST Follow-up Yale study with a separate set of masks.
% Compare the same shorter training budget with square and fourth roots.
if nargin<1, folder='data'; end
if nargin<2, out='contrast'; end
if nargin<3, seeds=401:440; end
if ~exist(out,'dir'), mkdir(out); end
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
s=load(fullfile(folder,'Y.mat')); X=s.X; y=s.y(:)'; K=max(y); n=numel(y);
fid=fopen(fullfile(out,'Y.csv'),'w'); assert(fid>=0);
file=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['seed,profile,seen,q,initial,loss,predicted,repeat,acc,nmi,purity,' ...
             'free_acc,free_nmi,free_purity,cpu\n']);
names={'v13','square','contrast'};
for i=seeds
    rng(151000+i,'twister'); order=randperm(n); J=order(1:ceil(.1*n)); L=y(J);
    for j=circshift(1:3,[0 mod(i,3)])
        if j==1
            o=gdnmf_v13_config(X,K);
        else
            o=gdnmf_v14_config(X,K,'contrast'); o.quarter_root=j==3;
        end
        o.seed=161000+i;
        ts=cputime;
        [H,m]=gdnmf_paper(X,J,L,K,o);
        cpu=cputime-ts;
        assert(all(diff(m.history(:,1))<=0) && numel(m.steps)==3);
        used=isfield(m,'predicted') && m.predicted;
        [~,r]=gdnmf_evaluate(H,y,K,10,171000+i,J,96);
        for t=1:10
            fprintf(fid,['%d,%s,%d,%d,%.12g,%.12g,%d,%d' repmat(',%.12g',1,7) '\n'],...
                i,names{j},numel(unique(L)),numel(J),m.history(1,1),m.history(end,1),used,t,...
                r.all(t,:),r.unlabeled(t,:),cpu);
        end
    end
    if exist('OCTAVE_VERSION','builtin'), fflush(fid); end
end
end
