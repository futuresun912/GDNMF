function v15_timing(id,folder,out)
%V15_TIMING Compare three masks at fixed pretraining. Reverse the order.
% The first, discarded pass warms all methods. K-means and I/O excluded.
if nargin<2, folder='data'; end
if nargin<3, out='clock'; end
if ~exist(out,'dir'), mkdir(out); end
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
s=load(fullfile(folder,[id '.mat'])); X=s.X; y=s.y(:)'; K=max(y); n=numel(y);
a14=gdnmf_v14_config(X,K,'parallel'); a15=gdnmf_v15_config(X,K);
fid=fopen(fullfile(out,[id '.csv']),'w'); assert(fid>=0);
cleanup=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'dataset,seed,position,profile,masks,pre_cpu,pre_wall,fit_cpu,fit_wall,initial,loss,matched\n');
J=cell(1,3); L=cell(1,3); names={'v14','v15','batch'};
for t=0:2
    seed=540+t;
    for j=1:3
        rng(151000+3*seed+j,'twister'); perm=randperm(n);
        J{j}=perm(1:ceil(.1*n)); L{j}=y(J{j});
    end
    a14.seed=161000+seed; a15.seed=a14.seed;
    ts=cputime; timer=tic;
    a=gdnmf_pretrain(X,a15);
    preWall=toc(timer); preCPU=cputime-ts;
    first=zeros(3,3); final=first; times=zeros(3,2);
    order=1:3; if t==2, order=3:-1:1; end
    for p=order
        o=a15; if p==1, o=a14; end
        H=cell(1,3); M=cell(1,3);
        ts=cputime; timer=tic;
        if p==3
            [H,M]=gdnmf_paper(X,J,L,K,o,a);
        else
            for j=1:3
                [H{j},M{j}]=gdnmf_paper(X,J{j},L{j},K,o,a);
            end
        end
        times(p,2)=toc(timer); times(p,1)=cputime-ts;
        for j=1:3
            first(p,j)=M{j}.history(1,1); final(p,j)=M{j}.history(end,1);
            assert(numel(M{j}.steps)==3 && all(diff(M{j}.history(:,1))<=0));
        end
        if p>1
            if exist('ref','var')
                assert(isequal(ref,H) && isequal(refModels,M),'Batch replay mismatch.');
                clear ref refModels
            else
                ref=H; refModels=M;
            end
        end
        clear H M
    end
    assert(isequal(first(1,:),first(2,:)) && isequal(first(2,:),first(3,:)));
    if t==0, continue; end
    for p=order
        fprintf(fid,'%s,%d,%d,%s,3,%.12g,%.12g,%.12g,%.12g,%.17g,%.17g,%d\n', ...
            id,seed,find(order==p),names{p},preCPU,preWall,times(p,:),sum(first(p,:)),sum(final(p,:)),p>1);
    end
    if exist('OCTAVE_VERSION','builtin'), fflush(fid); end
end
end
