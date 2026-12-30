function check_v2_diffusion(folder,out)
%CHECK_V2_DIFFUSION Compare mathematically equivalent propagation layouts.
% Alternate order and discard one warmup pair. No graph or I/O in timers.
if nargin<1, folder='data'; end
if nargin<2, out='v2_diffusion.csv'; end
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
fid=fopen(out,'w'); assert(fid>=0); closeFile=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'data,seed,steps,original_s,transposed_s,max_abs_error\n');
for name={'O','C','P27','AR'}
    id=name{1}; s=load(fullfile(folder,[id '.mat'])); n=numel(s.y); k=max(s.y);
    o=gdnmf_config(s.X,k,id); cc=gdnmf_graph(s.X,k,o); P=cc.P;
    for t=0:5
        rng(61000+t,'twister'); I=randperm(n); I=I(1:ceil(n*.1));
        S=full(sparse(I,s.y(I),1,n,k));
        order=[1,2]; if mod(t,2)==0, order=[2,1]; end
        for j=order
            if j==1
                timer=tic; A=S;
                for m=1:o.diffusion, A=(1-o.restart)*(P*A)+o.restart*S; end
                ref=toc(timer);
            else
                timer=tic; B=gdnmf_diffuse(P,S,o.diffusion,o.restart);
                opt=toc(timer);
            end
        end
        err=max(abs(A(:)-B(:))); assert(err<1e-12);
        if t==0, continue; end
        fprintf(fid,'%s,%d,%d,%.9g,%.9g,%.9g\n',id,t,o.diffusion,ref,opt,err);
        if exist('OCTAVE_VERSION','builtin'), fflush(fid); end
    end
end
end
