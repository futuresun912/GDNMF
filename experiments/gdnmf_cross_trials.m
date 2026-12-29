function gdnmf_cross_trials(X,y,K,opts,labels,id,out,seeds,radius)
%GDNMF_CROSS_TRIALS Enforce an identical path for two sets of four freezes.
% Input configurations must share pretraining and the three-step budget.
% The common path is fixed using observed labels only.
n=numel(y); models={'semi','fixed_left','fixed_right','fixed_both'};
assert(numel(opts)==2 && numel(labels)==2 && opts{1}.max_iter==3 && opts{2}.max_iter==3);
for seed=seeds
    rng(151000+seed,'twister'); order=randperm(n); J=order(1:ceil(.1*n));
    o=opts{1}; o.seed=161000+seed; a=gdnmf_pretrain(X,o);
    path=radius*ones(o.max_iter,1); accepted=zeros(o.max_iter,8);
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
            assert(all(m.encoder_loss<=m.history(1:end-1,1)) && all(m.history(2:end,1)<=m.encoder_loss));
            accepted(:,r)=m.steps; path=min(path,m.steps);
            initial(r)=m.history(1,1); loss(r)=m.history(end,1);
        end
        if isequal(previous,path), break; end
    end
    assert(all(initial==initial(1)) && all(all(bsxfun(@eq,accepted,path))));
    fid=fopen(fullfile(out,sprintf('%s_%d.csv',id,seed)),'w'); assert(fid>=0);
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
    fprintf('%s %d matched all 8 fits at %.4f %.4f %.4f\n',id,seed,path);
end
end
