function v15_cross(folder,out,seeds)
%V15_CROSS COIL20. One accepted path across two directions x four masks.
% Start one fifth of the parameter norm from each iterate. If any fit
% needs a smaller step, shrink the common path and rerun affected fits.
% No clustering, labels outside J, or final test scores enter this loop.
if nargin<1, folder='data'; end
if nargin<2, out='cross'; end
if nargin<3, seeds=501:506; end
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
if ~exist(out,'dir'), mkdir(out); end
s=load(fullfile(folder,'O.mat')); X=s.X; y=s.y(:)'; K=max(y); n=numel(y);
opts={gdnmf_v14_config(X,K,'parallel'),gdnmf_v15_config(X,K,'metric')};
labels={'v14','v15'}; models={'semi','fixed_left','fixed_right','fixed_both'};
for seed=seeds
    rng(151000+seed,'twister'); order=randperm(n); J=order(1:ceil(.1*n));
    o=opts{1}; o.seed=161000+seed; a=gdnmf_pretrain(X,o);
    path=.2*ones(o.max_iter,1); accepted=zeros(o.max_iter,8);
    codes=cell(1,8); initial=zeros(1,8); loss=initial;
    for pass=1:o.max_iter+1
        previous=path;
        for r=1:8
            if isequal(accepted(:,r),previous), continue; end
            j=1+(r>4); mask=mod(r-1,4); b=opts{j};
            b.seed=o.seed; b.schedule=previous; b.tol=0;
            b.freeze_left=bitand(mask,1)>0; b.freeze_right=bitand(mask,2)>0;
            [codes{r},m]=gdnmf_paper(X,J,y(J),K,b,a);
            assert(numel(m.steps)==numel(path) && all(diff(m.history(:,1))<=0));
            accepted(:,r)=m.steps; path=min(path,m.steps);
            initial(r)=m.history(1,1); loss(r)=m.history(end,1);
        end
        if isequal(previous,path), break; end
    end
    assert(all(initial==initial(1)) && all(all(bsxfun(@eq,accepted,path))));
    fid=fopen(fullfile(out,sprintf('O_%d.csv',seed)),'w'); assert(fid>=0);
    cleanup=onCleanup(@()fclose(fid)); %#ok<NASGU>
    fprintf(fid,'seed,profile,model,initial,loss,step1,step2,step3,repeat,acc,nmi,purity,free_acc,free_nmi,free_purity\n');
    for r=1:8
        [~,v]=gdnmf_evaluate(codes{r},y,K,10,171000+seed,J,96);
        for k=1:10
            fprintf(fid,['%d,%s,%s,%.17g,%.17g,%.17g,%.17g,%.17g,%d' repmat(',%.12g',1,6) '\n'], ...
                seed,labels{1+(r>4)},models{1+mod(r-1,4)},initial(r),loss(r),path,k,v.all(k,:),v.unlabeled(k,:));
        end
    end
    clear cleanup
    fprintf('COIL20 %d matched all 8 fits at %.4f %.4f %.4f\n',seed,path);
end
end
