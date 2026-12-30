function time_v2(folder,out,repeats,reference_layout)
%TIME_V2 Alternate complete V1/V2 fits, including graph work, excluding scoring.
if nargin<1, folder='data'; end
if nargin<2, out='v2_timing.csv'; end
if nargin<3, repeats=4; end
if nargin<4, reference_layout=false; end
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
fid=fopen(out,'w'); assert(fid>=0); closeFile=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'data,trial,first,v1_s,v2_s,graph_s,warm_s,refine_s,v1_steps,v2_steps\n');
for code={'Y','O','C','P27','AR'}
    id=code{1}; s=load(fullfile(folder,[id '.mat'])); n=numel(s.y); K=max(s.y);
    old=preset(id); o=gdnmf_config(s.X,K,id);
    o.reference_layout=reference_layout;
    for t=0:repeats
        rng(61000+t,'twister'); I=randperm(n); I=I(1:ceil(n*.1)); y=s.y(I);
        old.seed=71000+t; o.seed=old.seed;
        order=[1,2]; if mod(t,2)==0, order=[2,1]; end
        for j=order
            timer=tic;
            if j==1
                [H,m]=gdnmf_fit(s.X,I,y,K,old);
                v1=toc(timer); it1=size(m.history,1)-1;
            else
                cc=gdnmf_graph(s.X,K,o); graph=toc(timer);
                init=gdnmf_warm(cc,I,y,o); warm=toc(timer)-graph;
                [H,m]=gdnmf_refine(s.X,init,I,y,K,o);
                v2=toc(timer); it2=size(m.history,1)-1;
                clear cc init
            end
            assert(all(isfinite(H(:))) && all(diff(m.history(:,1))<=0));
            clear H m
        end
        if t==0, continue; end
        fprintf(fid,'%s,%d,v%d,%.9g,%.9g,%.9g,%.9g,%.9g,%d,%d\n', ...
            id,t,order(1),v1,v2,graph,warm,v2-graph-warm,it1,it2);
        if exist('OCTAVE_VERSION','builtin'), fflush(fid); end
        fprintf('%s trial %d: V1 %.3fs V2 %.3fs\n',id,t,v1,v2);
    end
end
end
