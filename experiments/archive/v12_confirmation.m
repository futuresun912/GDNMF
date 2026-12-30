function v12_confirmation(folder,out,ids)
%V12_CONFIRMATION Additional random masks, separated from the primary study.
% Compare fixed versions on all five matrices at the full three-sweep budget.
if nargin<1, folder='data'; end
if nargin<2, out='confirmation'; end
if nargin<3, ids={'Y','O','AR','C','P27'}; end
if ~exist(out,'dir'), mkdir(out); end
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
for key=ids
    d=key{1};
    s=load(fullfile(folder,[d '.mat']));
    X=s.X; y=s.y(:)'; n=numel(y); K=max(y);
    fid=fopen(fullfile(out,[d '.csv']),'w'); assert(fid>=0);
    file=onCleanup(@()fclose(fid));
    fprintf(fid,['dataset,seed,model,q,initial,loss,repeat,acc,nmi,purity,' ...
        'free_acc,free_nmi,free_purity\n']);
    for seed=261:263
        rng(151000+seed,'twister'); perm=randperm(n); J=perm(1:ceil(.1*n));
        o=gdnmf_v12_config(X,K); o.seed=161000+seed;
        a=gdnmf_pretrain(X,o);
        for model={'v11','joint','code'}
            name=model{1};
            if strcmp(name,'v11')
                b=gdnmf_v11_config(X,K);
            else
                b=gdnmf_v12_config(X,K,name);
            end
            b.seed=o.seed;
            [H,m]=gdnmf_paper(X,J,y(J),K,b,a);
            if strcmp(name,'v11'), init=m.history(1,:); H0=m.init; end
            assert(isequal(init,m.history(1,:)) && isequal(H0,m.init));
            assert(numel(m.steps)==3 && all(diff(m.history(:,1))<=0));
            [v,r]=gdnmf_evaluate(H,y,K,10,171000+seed,J,96);
            for j=1:10
                fprintf(fid,['%s,%d,%s,%d,%.12g,%.12g,%d' repmat(',%.12g',1,6) '\n'], ...
                    d,seed,name,numel(J),init(1),m.history(end,1),j,r.all(j,:),r.unlabeled(j,:));
            end
            fprintf('%s %d %s %.4f %.4f %.4f\n',d,seed,name,v);
            if exist('OCTAVE_VERSION','builtin'), fflush(fid); fflush(stdout); end
        end
    end
    clear file
end
end
