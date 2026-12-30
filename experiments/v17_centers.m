function v17_centers(id,folder,runs,out,seeds)
%V17_CENTERS Hold the exact k-means++ sample indices fixed within a quartet.
% Use only previously accepted scalar steps. Verify replayed loss. Select
% all center indices from the common label-free code before refinement.
if nargin<2, folder='data'; end
if nargin<3, runs='runs'; end
if nargin<4, out='centers'; end
if nargin<5, seeds=701:706; end
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
if ~exist(out,'dir'), mkdir(out); end
s=load(fullfile(folder,[id '.mat'])); X=s.X; y=s.y(:)'; K=max(y);
names={'semi','fixed_left','fixed_right','fixed_both'};
for seed=seeds
    rng(151000+seed,'twister'); perm=randperm(numel(y)); I=perm(1:ceil(.1*numel(y)));
    o=gdnmf_v17_config(X,K); o.seed=161000+seed; o.tol=0;
    a=gdnmf_pretrain(X,o);
    file=sprintf('%s_sync17_%d.csv',id,seed);
    rows=dlmread(fullfile(runs,'traces',file),',',1,4);
    assert(isequal(size(rows),[12 8]) && isequal(rows(:,1),repmat((1:3)',4,1)));
    o.schedule=rows(1:3,2); assert(isequal(rows(:,2),repmat(o.schedule,4,1)));
    fid=fopen(fullfile(out,file),'w'); assert(fid>=0);
    cleanup=onCleanup(@()fclose(fid)); %#ok<NASGU>
    fprintf(fid,'dataset,seed,model,repeat,centers,loss,acc,nmi,purity,free_acc,free_nmi,free_purity\n');
    for j=1:4
        o.freeze_left=bitand(j-1,1)>0; o.freeze_right=bitand(j-1,2)>0;
        [H,m]=gdnmf_paper(X,I,y(I),K,o,a);
        assert(isequal(m.steps,o.schedule) && all(abs(m.history(2:end,1)-rows(3*j-2:3*j,6))<=1e-10*max(1,m.history(1,1))));
        if j==1
            init=m.init;
            % Dummy labels have no role in choosing indices.
            [~,ref]=gdnmf_evaluate(init,ones(size(y)),K,10,171000+seed,[],96);
        else
            assert(isequal(init,m.init));
        end
        [~,r]=gdnmf_evaluate(H,y,K,10,171000+seed,I,0,true,ref.centers);
        for k=1:10
            ix=sprintf('%d ',ref.centers(:,k));
            fprintf(fid,['%s,%d,%s,%d,%s,%.17g' repmat(',%.12g',1,6) '\n'], ...
                id,seed,names{j},k,strtrim(ix),m.history(end,1),r.all(k,:),r.unlabeled(k,:));
        end
    end
    clear cleanup
    fprintf('%s %d matched centers and step replay passed.\n',id,seed);
end
end
