function v12_scaling(folder,out)
%V12_SCALING Measure the gradient-transport kernel and check the optional
% grouped profile on the five datasets. Real-data runs use two fixed seeds.
if nargin<1, folder='data'; end
if nargin<2, out='scaling'; end
if ~exist(out,'dir'), mkdir(out); end
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
fid=fopen(fullfile(out,'kernel.csv'),'w'); assert(fid>=0);
file=onCleanup(@()fclose(fid));
fprintf(fid,'samples,observed,classes,groups,repeat,exact_cpu,grouped_cpu,relative_error\n');
rng(12002,'twister');
for n=[2048 4096 8192 16384]
    K=20; q=ceil(n/10); J=1:q;
    labels=mod(0:q-1,K)+1;
    H=rand(64,n,'single'); B=rand(128,n,'single'); v=randn(64,q,'single');
    % Random inputs stress the arithmetic. Do not interpret kernel error
    % on these columns as an estimate of real-data clustering quality.
    for j=0:5
        for pass=1:2
            t=cputime;
            if mod(j+pass,2)
                D=gdnmf_transfer(H,J,v,10,256,B,.25);
                exact=cputime-t;
            else
                pool=gdnmf_reference_groups(labels,4);
                A=gdnmf_transfer(H,J,v,10,256,B,.25,pool);
                grouped=cputime-t;
            end
        end
        assert(all(isfinite(A(:))) && all(isfinite(D(:))));
        if j>0
            err=norm(A-D,'fro')/norm(D,'fro');
            fprintf(fid,'%d,%d,%d,%d,%d,%.12g,%.12g,%.12g\n',n,q,K,numel(pool.counts),j,exact,grouped,err);
        end
    end
end
clear file
fid=fopen(fullfile(out,'bounded.csv'),'w'); assert(fid>=0);
file=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'dataset,seed,observed,groups,initial,loss,repeat,acc,nmi,purity,free_acc,free_nmi,free_purity\n');
for key={'Y','O','AR','C','P27'}
    d=key{1};
    data=load(fullfile(folder,[d '.mat']));
    X=data.X; y=data.y(:)'; n=numel(y); K=max(y);
    o=gdnmf_v12_config(X,K,'bounded');
    for seed=241:242
        rng(151000+seed,'twister'); perm=randperm(n); J=perm(1:ceil(.1*n));
        o.seed=161000+seed;
        [H,m]=gdnmf_paper(X,J,y(J),K,o);
        assert(all(diff(m.history(:,1))<=0) && m.references<=min(numel(J),4*K));
        [~,r]=gdnmf_evaluate(H,y,K,10,171000+seed,J,96);
        for k=1:10
            fprintf(fid,['%s,%d,%d,%d,%.12g,%.12g,%d' repmat(',%.12g',1,6) '\n'], ...
                d,seed,numel(J),m.references,m.history(1,1),m.history(end,1),k,r.all(k,:),r.unlabeled(k,:));
        end
        fprintf('%s bounded %d with %d/%d references\n',d,seed,m.references,numel(J));
        if exist('OCTAVE_VERSION','builtin'), fflush(fid); fflush(stdout); end
    end
end
end
