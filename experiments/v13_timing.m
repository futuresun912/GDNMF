function v13_timing(id,folder,out)
%V13_TIMING Compare three complete solvers in all six orders after warm-up.
% Direct is V13 without arithmetic shortcuts. All pretraining is timed
% separately, with one copy charged to each standalone model.
if nargin<2, folder='data'; end
if nargin<3, out='timing'; end
if ~exist(out,'dir'), mkdir(out); end
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
s=load(fullfile(folder,[id '.mat'])); X=s.X; y=s.y(:)'; K=max(y); n=numel(y);
options={gdnmf_v12_config(X,K),gdnmf_v13_config(X,K,'direct'),gdnmf_v13_config(X,K)};
names={'v12','direct','v13'}; orders=perms(1:3);
fid=fopen(fullfile(out,[id '.csv']),'w'); assert(fid>=0);
file=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['dataset,seed,profile,position,model,initial,loss,pre_cpu,fit_cpu,' ...
    'pre_wall,fit_wall,steps,relative_code_error,relative_loss_error\n']);
for t=0:6
    seed=280+max(1,t);
    rng(151000+seed,'twister'); perm=randperm(n); J=perm(1:ceil(.1*n));
    records=cell(3,2); labels=y(J);
    for k=1:3
        j=orders(max(1,t),k);
        o=options{j}; o.seed=161000+seed;
        ts=cputime; timer=tic;
        a=gdnmf_pretrain(X,o);
        wall=toc(timer); cpu=cputime-ts;
        assert(~a.warm);
        if k==1, ref=a; end
        for name={'F','G','L','R','S'}
            assert(isequal(ref.(name{1}),a.(name{1})),'Different starting factors.');
        end
        for b=1:2
            I=J; L=labels;
            if b==1, I=[]; L=[]; end
            ts=cputime; timer=tic;
            [H,m]=gdnmf_paper(X,I,L,K,o,a);
            fit=toc(timer); fitCPU=cputime-ts;
            assert(all(diff(m.history(:,1))<=0) && numel(m.steps)==3);
            records{j,b}=struct('H',H,'loss',m.history(end,1),'initial',m.history(1,1),...
                'times',[cpu fitCPU wall fit],'order',k);
            clear m
        end
        clear a
    end
    clear ref
    if t==0, continue; end
    models={'unsup','semi'};
    for b=1:2
        q=records{2,b}; v=records{3,b};
        dh=norm(double(v.H)-double(q.H),'fro')/max(norm(double(q.H),'fro'),eps);
        dl=abs(v.loss-q.loss)/max(eps,q.loss);
        for j=1:3
            r=records{j,b}; assert(r.initial==q.initial);
            fprintf(fid,['%s,%d,%s,%d,%s,%.12g,%.12g' repmat(',%.12g',1,4) ',3,%.12g,%.12g\n'],...
                id,seed,names{j},r.order,models{b},r.initial,r.loss,r.times,dh,dl);
        end
    end
    if exist('OCTAVE_VERSION','builtin'), fflush(fid); end
end
end
