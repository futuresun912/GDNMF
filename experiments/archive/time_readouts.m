function time_readouts(folder,out,pairs,steps)
%TIME_READOUTS Matched CPU and wall times with optional local underflow handling.
% From the repository root after preparing COIL20:
%   addpath experiments
%   time_readouts('data','readouts.csv',3,64)
% Timings exclude the shared random NMF and the subsequent clustering.
if nargin<1, folder='data'; end
if nargin<2, out='readouts.csv'; end
if nargin<3, pairs=3; end
if nargin<4, steps=64; end
validateattributes(pairs,{'numeric'},{'scalar','positive','integer','finite'});
validateattributes(steps,{'numeric'},{'scalar','positive','integer','finite'});
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
s=load(fullfile(folder,'O.mat')); X=s.X; K=max(s.y);
o=gdnmf_v6_config(); o.seed=161001; o.max_iter=steps; o.tol=0;
po=gdnmf_paper_config(); po.seed=o.seed; po.left=5; po.right=5;
a=gdnmf_pretrain(X,po);
w=o; w.max_iter=2;
for b=[false true], w.flush_readouts=b; gdnmf_paper(X,[],[],K,w,a); end
fid=fopen(out,'w'); assert(fid>=0); cleanup=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['pair,steps,flush_first,ref_s,flush_s,ref_cpu,flush_cpu,ref_subnormal_W,' ...
    'flush_subnormal_W,loss_rel_diff,code_rel_diff,changed_ids\n']);
for i=1:pairs
    order=[1 2]; if mod(i,2)==0, order=[2 1]; end
    for j=order
        o.flush_readouts=j==2;
        before=cputime; timer=tic;
        [H{j},m]=gdnmf_paper(X,[],[],K,o,a);
        wall(j)=toc(timer); cpu(j)=cputime-before;
        assert(numel(m.steps)==steps && all(isfinite(m.history(:))) && all(diff(m.history(:,1))<=0));
        loss(j)=m.history(end,1); W=m.params.W;
        count(j)=nnz(W>0 & W<realmin(class(W)));
    end
    assert(count(2)==0);
    for j=1:2, [~,~,z{j}]=gdnmf_evaluate(H{j},s.y,K,10,171000+i,[],96); end
    delta=norm(double(H{2})-double(H{1}),'fro')/max(eps,norm(double(H{1}),'fro'));
    fprintf(fid,'%d,%d,%d,%.12g,%.12g,%.12g,%.12g,%d,%d,%.12g,%.12g,%d\n', ...
        i,steps,order(1)==2,wall,cpu,count,abs(loss(2)-loss(1))/max(eps,loss(1)),delta,nnz(z{1}~=z{2}));
    if exist('OCTAVE_VERSION','builtin'), fflush(fid); end
end
end
