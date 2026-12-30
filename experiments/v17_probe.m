function v17_probe(id,folder,out,seeds)
%V17_PROBE Isolate first-step label flow and time equal-output mask batches.
% The step is common across original and permuted assignments and both
% profiles. Class counts are conserved. No evaluation labels used.
if nargin<2, folder='data'; end
if nargin<3, out='probe'; end
if nargin<4, seeds=731:732; end
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
if ~exist(out,'dir'), mkdir(out); end
s=load(fullfile(folder,[id '.mat'])); X=s.X; y=s.y(:)'; K=max(y);
n=size(X,2); q=ceil(.1*n); assert(3*q<=n);
for seed=seeds
    rng(151000+seed,'twister'); perm=randperm(n);
    J=cell(1,3); L=cell(1,3);
    for j=1:3
        J{j}=perm((j-1)*q+(1:q)); L{j}=y(J{j});
    end
    shuffled=L{1}(randperm(q));
    assert(any(shuffled~=L{1}));
    base=gdnmf_v16_config(X,K); base.seed=161000+seed;
    o=gdnmf_v17_config(X,K); o.seed=base.seed;
    a=gdnmf_pretrain(X,o);
    options={base,o}; names={'v16','v17'};
    step=o.step/4;
    for attempt=1:12
        observed=cell(2,2); accepted=zeros(2,2);
        for i=1:2
            p=options{i}; p.schedule=step; p.max_iter=1; p.tol=0;
            [~,z]=gdnmf_paper(X,{J{1},J{1}},{L{1},shuffled},K,p,a);
            for j=1:2
                assert(numel(z{j}.steps)==1);
                observed{i,j}=z{j}.params; accepted(i,j)=z{j}.steps;
            end
        end
        if all(accepted(:)==step), break; end
        step=min(accepted(:));
    end
    assert(all(accepted(:)==step));
    change=zeros(2,5);
    for i=1:2
        u=observed{i,1}; v=observed{i,2};
        change(i,:)=[rel(u.F,v.F),rel(u.L{1},v.L{1}),rel(u.S,v.S),rel(u.R{1},v.R{1}),rel(u.H,v.H)];
    end
    assert(all(change(1,1:3)==0),'The V16 first basis step must be label blind.');
    clear observed u v z
    % Both paths receive the same pretraining cache. Exclude evaluation.
    order=1:2; if mod(seed,2)==0, order=[2 1]; end
    times=zeros(2,2);
    for method=order
        ts=cputime; timer=tic;
        if method==1
            separate=cell(1,3);
            for j=1:3, [~,separate{j}]=gdnmf_paper(X,J{j},L{j},K,o,a); end
        else
            [~,batch]=gdnmf_paper(X,J,L,K,o,a);
        end
        times(method,:)=[cputime-ts toc(timer)];
    end
    assert(isequaln(separate,batch),'Batched fits changed the trajectory or factors.');
    clear separate batch
    file=fullfile(out,sprintf('%s_%d.csv',id,seed));
    fid=fopen(file,'w'); assert(fid>=0); closer=onCleanup(@()fclose(fid)); %#ok<NASGU>
    fprintf(fid,'dataset,seed,profile,step,F,L,S,R,H,separate_cpu,separate_wall,batch_cpu,batch_wall,masks_equal\n');
    for i=1:2
        fprintf(fid,['%s,%d,%s' repmat(',%.17g',1,10) ',3\n'],id,seed,names{i},step,change(i,:),times(1,:),times(2,:));
    end
    clear closer
    fprintf('%s %d F change %.6g batch CPU ratio %.3g\n',id,seed,change(2,1),times(1,1)/times(2,1));
end
end

function r=rel(a,b)
r=norm(double(a-b),'fro')/max(norm(double(a),'fro'),eps);
end
