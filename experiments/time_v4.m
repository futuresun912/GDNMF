function time_v4(folder,out,pairs,ids)
%TIME_V4 Complete guided fit times, discarding a warmup and alternating order.
% Includes feature mapping, dictionary, KRR, decoder and refinement. Excludes
% loading and clustering. Each pair uses the same data, split and step limit.
if nargin<1, folder='data'; end
if nargin<2, out='v4_times.csv'; end
if nargin<3, pairs=4; end
if nargin<4, ids={'Y','C','O','P27','AR'}; end
validateattributes(pairs,{'numeric'},{'scalar','integer','positive','finite'});
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
fid=fopen(out,'w'); assert(fid>=0); closeFile=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'data,seed,first,v3_wall,v4_wall,v3_cpu,v4_cpu,v3_steps,v4_steps,v3_rank,v4_rank\n');
for name=ids
    id=name{1}; s=load(fullfile(folder,[id '.mat'])); X=s.X; K=max(s.y); n=numel(s.y);
    a=gdnmf_v3_config(X,K,id); b=gdnmf_v4_config(X,K,id);
    for t=0:pairs
        rng(121000+t,'twister'); p=randperm(n); J=p(1:ceil(.1*n)); y=s.y(J);
        a.seed=131000+t; b.seed=a.seed;
        order=[1 2]; if mod(t,2)==0, order=fliplr(order); end
        for j=order
            start=cputime; timer=tic;
            if j==1, [H,m]=gdnmf_v3(X,J,y,K,a);
            else, [H,m]=gdnmf_v4(X,J,y,K,b);
            end
            elapsed(j)=toc(timer); cpu(j)=cputime-start; it(j)=size(m.history,1)-1;
            r(j)=size(H,1);
            assert(all(isfinite(H(:))) && all(diff(m.history(:,1))<=0));
            clear H m
        end
        if t>0
            fprintf(fid,'%s,%d,v%d,%.9g,%.9g,%.9g,%.9g,%d,%d,%d,%d\n',id,t,order(1)+2,elapsed,cpu,it,r);
            if exist('OCTAVE_VERSION','builtin'), fflush(fid); end
        end
    end
end
end
