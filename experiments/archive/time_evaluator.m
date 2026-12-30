function time_evaluator(folder,out,pairs,repeats)
%TIME_EVALUATOR Alternate full and accelerated evaluation on fixed codes.
% Run from the repository root after preparing Yale and ARface.
if nargin<1, folder='data'; end
if nargin<2, out='evaluation_time.csv'; end
if nargin<3, pairs=4; end
if nargin<4, repeats=3; end
validateattributes(pairs,{'numeric'},{'scalar','positive','integer','finite'});
validateattributes(repeats,{'numeric'},{'scalar','positive','integer','finite'});
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
fid=fopen(out,'w'); assert(fid>=0); closer=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'dataset,pair,repeats,fast_first,full_wall,fast_wall,full_cpu,fast_cpu,changed_ids\n');
for name={'Y','AR'}
    id=name{1}; d=load(fullfile(folder,[id '.mat'])); K=max(d.y);
    H=paper_seed(d.X,K,id,gdnmf_paper_config());
    rng(151001,'twister'); p=randperm(numel(d.y)); idx=p(1:ceil(.1*numel(p)));
    for t=0:pairs
        order=[1 2]; if mod(t,2)==0, order=[2 1]; end
        for j=order
            before=cputime; timer=tic;
            [v{j},r{j},z{j}]=gdnmf_evaluate(H,d.y,K,repeats,171000+t,idx,96,j==2);
            wall(j)=toc(timer); cpu(j)=cputime-before;
        end
        assert(isequaln(v{1},v{2}) && isequaln(r{1},r{2}) && isequal(z{1},z{2}));
        if t>0
            fprintf(fid,'%s,%d,%d,%d,%.12g,%.12g,%.12g,%.12g,%d\n', ...
                    id,t,repeats,order(1)==2,wall,cpu,nnz(z{1}~=z{2}));
            if exist('OCTAVE_VERSION','builtin'), fflush(fid); end
        end
    end
end
end
