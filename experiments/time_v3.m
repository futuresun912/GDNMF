function time_v3(folder,out,pairs)
%TIME_V3 End-to-end V2/V3 fit timings. Alternate order and discard a warmup.
% Use the same split and six-step limit. Include all preprocessing, no scoring.
if nargin<1, folder='data'; end
if nargin<2, out='v3_times.csv'; end
if nargin<3, pairs=2; end
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
fid=fopen(out,'w'); assert(fid>=0); closeFile=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'data,seed,first,v2_wall,v3_wall,v2_cpu,v3_cpu,v2_steps,v3_steps\n');
for name={'Y','C','O','P27','AR'}
    id=name{1}; s=load(fullfile(folder,[id '.mat'])); X=s.X; K=max(s.y); n=numel(s.y);
    a=gdnmf_config(X,K,id); b=gdnmf_v3_config(X,K,id);
    for t=0:pairs
        rng(91000+t,'twister'); p=randperm(n); J=p(1:ceil(.1*n)); y=s.y(J);
        a.seed=101000+t; b.seed=a.seed;
        order=[1,2]; if mod(t,2)==0, order=fliplr(order); end
        for j=order
            start=cputime; timer=tic;
            if j==1, [H,m]=gdnmf_v2(X,J,y,K,a);
            else, [H,m]=gdnmf_v3(X,J,y,K,b);
            end
            elapsed(j)=toc(timer); cpu(j)=cputime-start; it(j)=size(m.history,1)-1;
            assert(all(isfinite(H(:))) && all(diff(m.history(:,1))<=0));
            clear H m
        end
        if t>0
            fprintf(fid,'%s,%d,v%d,%.9g,%.9g,%.9g,%.9g,%d,%d\n',id,t,order(1)+1,elapsed,cpu,it);
            if exist('OCTAVE_VERSION','builtin'), fflush(fid); end
        end
    end
end
end
