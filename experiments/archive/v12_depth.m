function v12_depth(folder,out,seeds)
%V12_DEPTH Fixed-alpha and fixed-decay sweep for the right panel of Fig. 3.
% The supplemental depth experiment uses r=.3, alpha=100. Use the same
% label masks, initial factors for common prefixes and evaluation as V12.
if nargin<1, folder='data'; end
if nargin<2, out='depth'; end
if nargin<3, seeds=241:246; end
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
if ~exist(out,'dir'), mkdir(out); end
for key={'Y','O','P27'}
    id=key{1}; s=load(fullfile(folder,[id '.mat']));
    X=s.X; y=s.y(:)'; n=numel(y); K=max(y);
    o=gdnmf_v12_config(X,K); o.alpha=100; o.decay_rate=.3;
    for seed=seeds
        rng(151000+seed,'twister'); J=randperm(n); J=J(1:ceil(.1*n));
        o.seed=161000+seed;
        a=gdnmf_prefixes(X,o); mask=sprintf('%d-',J);
        path=fullfile(out,sprintf('%s_%03d.csv',id,seed));
        fid=fopen(path,'w'); assert(fid>=0); file=onCleanup(@()fclose(fid));
        fprintf(fid,['dataset,seed,classes,n,q,mask,depth,rank,alpha,decay,' ...
            'initial,loss,repeat,acc,nmi,purity,free_acc,free_nmi,free_purity\n']);
        for d=1:5
            b=o; b.left=d; b.right=d;
            [H,m]=gdnmf_paper(X,J,y(J),K,b,a);
            assert(all(isfinite(H(:))) && all(H(:)>=0));
            assert(all(diff(m.history(:,1))<=0));
            [v,r]=gdnmf_evaluate(H,y,K,10,171000+seed,J,96);
            for j=1:10
                fprintf(fid,['%s,%d,%d,%d,%d,%s,%d,%d,%g,%g,%.12g,%.12g,%d' ...
                    repmat(',%.12g',1,6) '\n'],id,seed,K,n,numel(J),mask(1:end-1), ...
                    d,size(H,1),b.alpha,b.decay_rate,m.history(1,1),m.history(end,1), ...
                    j,r.all(j,:),r.unlabeled(j,:));
            end
            fprintf('%s %d depth %d NMI %.4f\n',id,seed,d,v(2));
            if exist('OCTAVE_VERSION','builtin'), fflush(fid); fflush(stdout); end
        end
        clear file
    end
end
end
