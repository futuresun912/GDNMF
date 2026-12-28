function v14_timing(id,folder,out)
%V14_TIMING Six orders of three complete fits. Evaluate only after timing.
% Each standalone fit is charged its full pretraining plus refinement.
% The matched control reuses the V13 factors and is excluded from the clocks.
if nargin<2, folder='data'; end
if nargin<3, out='timing'; end
if ~exist(out,'dir'), mkdir(out); end
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
s=load(fullfile(folder,[id '.mat'])); X=s.X; y=s.y(:)'; K=max(y); n=numel(y);
options={gdnmf_v13_config(X,K),gdnmf_v14_config(X,K),gdnmf_v14_config(X,K,'lean')};
names={'v13','joint','lean','matched'}; orders=perms(1:3);
fid=fopen(fullfile(out,[id '.csv']),'w'); assert(fid>=0);
file=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['dataset,seed,profile,position,model,initial,loss,pre_cpu,fit_cpu,' ...
    'pre_wall,fit_wall,steps,predicted,repeat,acc,nmi,purity,free_acc,free_nmi,free_purity\n']);
for t=0:6
    seed=320+max(1,t);
    rng(151000+seed,'twister'); perm=randperm(n); J=perm(1:ceil(.1*n));
    records=cell(4,2); labels=y(J);
    for k=1:3
        j=orders(max(1,t),k);
        o=options{j}; o.seed=161000+seed;
        ts=cputime; timer=tic;
        a=gdnmf_pretrain(X,o);
        wall=toc(timer); cpu=cputime-ts;
        if j==1, ref=a; end
        for b=1:2
            I=J; L=labels;
            if b==1, I=[]; L=[]; end
            ts=cputime; timer=tic;
            [H,m]=gdnmf_paper(X,I,L,K,o,a);
            fit=toc(timer); fitCPU=cputime-ts;
            records{j,b}=record(H,m,[cpu fitCPU wall fit],k);
            clear m H
        end
        clear a
    end
    if t==0, clear ref; continue; end
    o=gdnmf_v14_config(X,K,'matched'); o.seed=161000+seed;
    [H,m]=gdnmf_paper(X,J,labels,K,o,ref);
    records{4,2}=record(H,m,nan(1,4),0);
    assert(records{1,2}.initial==records{4,2}.initial);
    clear ref H m
    models={'unsup','semi'};
    for j=1:4
        for b=1:2
            r=records{j,b}; if isempty(r), continue; end
            [~,v]=gdnmf_evaluate(r.H,y,K,10,171000+seed,J,96);
            for h=1:10
                fprintf(fid,['%s,%d,%s,%d,%s,%.12g,%.12g' repmat(',%.12g',1,4) ...
                    ',3,%d,%d' repmat(',%.12g',1,6) '\n'],id,seed,names{j},r.order,...
                    models{b},r.initial,r.loss,r.times,r.predicted,h,v.all(h,:),v.unlabeled(h,:));
            end
        end
    end
    if exist('OCTAVE_VERSION','builtin'), fflush(fid); end
end
end

function r=record(H,m,times,order)
assert(all(diff(m.history(:,1))<=0) && numel(m.steps)==3 && all(isfinite(H(:))) && all(H(:)>=0));
r=struct('H',H,'loss',m.history(end,1),'initial',m.history(1,1),...
         'times',times,'order',order,'predicted',isfield(m,'predicted') && m.predicted);
end
