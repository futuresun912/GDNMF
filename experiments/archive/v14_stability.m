function v14_stability(folder,out,seeds)
%V14_STABILITY Independent Yale masks. Compare both changes factorially.
if nargin<1, folder='data'; end
if nargin<2, out='stability'; end
if nargin<3, seeds=341:380; end
if ~exist(out,'dir'), mkdir(out); end
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
s=load(fullfile(folder,'Y.mat')); X=s.X; y=s.y(:)'; K=max(y); n=numel(y);
fid=fopen(fullfile(out,'Y.csv'),'w'); assert(fid>=0);
file=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['seed,profile,seen,q,initial,loss,predicted,repeat,acc,nmi,purity,' ...
             'free_acc,free_nmi,free_purity\n']);
names={'v13','matched','parallel','joint'};
for i=seeds
    rng(151000+i,'twister'); order=randperm(n); J=order(1:ceil(.1*n)); L=y(J);
    for j=1:4
        if j==1, o=gdnmf_v13_config(X,K);
        else, o=gdnmf_v14_config(X,K,names{j}); end
        o.seed=161000+i;
        if mod(j,2)==1, a=gdnmf_pretrain(X,o); end
        [H,m]=gdnmf_paper(X,J,L,K,o,a);
        assert(all(diff(m.history(:,1))<=0) && numel(m.steps)==3);
        if mod(j,2)==1
            init=m.init; first=m.history(1,:);
        else
            assert(isequal(init,m.init) && isequal(first,m.history(1,:)));
        end
        used=isfield(m,'predicted') && m.predicted;
        [~,r]=gdnmf_evaluate(H,y,K,10,171000+i,J,96);
        for t=1:10
            fprintf(fid,['%d,%s,%d,%d,%.12g,%.12g,%d,%d' repmat(',%.12g',1,6) '\n'],...
                i,names{j},numel(unique(L)),numel(J),first(1),m.history(end,1),used,t,...
                r.all(t,:),r.unlabeled(t,:));
        end
    end
    if exist('OCTAVE_VERSION','builtin'), fflush(fid); end
end
end
