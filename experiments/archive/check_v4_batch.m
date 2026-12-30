function check_v4_batch(folder,out,ids,repeats)
%CHECK_V4_BATCH Compare three single-mask calls with one three-mask call.
% Also test projected scores on the same held-out columns at depths 2..5.
if nargin<1, folder='data'; end
if nargin<2, out='v4_extra'; end
if nargin<3, ids={'Y','O','P27'}; end
if nargin<4, repeats=2; end
if ~exist(out,'dir'), mkdir(out); end
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
a=fopen(fullfile(out,'batch.csv'),'w'); assert(a>=0); ca=onCleanup(@()fclose(a)); %#ok<NASGU>
b=fopen(fullfile(out,'bounded.csv'),'w'); assert(b>=0); cb=onCleanup(@()fclose(b)); %#ok<NASGU>
fprintf(a,'data,repeat,first,single_wall,batch_wall,single_cpu,batch_cpu,max_difference\n');
fprintf(b,'data,depth,seed,raw_mse,bounded_mse,acc,abstain,raw_max\n');
for name=ids
    id=name{1}; s=load(fullfile(folder,[id '.mat'])); X=s.X; y=s.y; K=max(y);
    n=numel(y); q=ceil(n/10); o=gdnmf_v4_config(X,K,id);
    J=cell(1,3); labels=J; free=J; separate=J;
    for t=1:3
        rng(121000+t,'twister'); p=randperm(n);
        J{t}=p(1:q); labels{t}=y(J{t}); free{t}=p(q+1:end);
    end
    % Warm up one full fit. Both paths use identical settings.
    gdnmf_v4(X,J{1},labels{1},K,o);
    for t=1:repeats
        order=[1 2]; if mod(t,2)==0, order=[2 1]; end
        for j=order
            start=cputime; timer=tic;
            if j==1
                for h=1:3, separate{h}=gdnmf_v4(X,J{h},labels{h},K,o); end
            else
                batch=gdnmf_v4(X,J,labels,K,o);
            end
            elapsed(j)=toc(timer); cpu(j)=cputime-start;
        end
        err=max(cellfun(@(x,z)max(abs(x(:)-z(:))),batch,separate));
        assert(err==0,'Batch and separate fits differ.');
        fprintf(a,'%s,%d,%d,%.10g,%.10g,%.10g,%.10g,%.10g\n',id,t,order(1),elapsed,cpu,err);
        if exist('OCTAVE_VERSION','builtin'), fflush(a); end
    end
    o.balance=0; d=gdnmf_anchors(X,K,o);
    for depth=2:5
        o.left=depth; o.right=depth;
        for t=1:3
            o.seed=131000+t;
            [~,m]=gdnmf_refine(X,d.H,J{t},labels{t},K,o);
            I=free{t}; [pred,S,P]=gdnmf_predict(m,I);
            Y=full(sparse(y(I),1:numel(I),1,K,numel(I)));
            raw=sum((double(S)-Y).^2,1); bounded=sum((P-Y).^2,1);
            assert(all(bounded<=raw+1e-10) && all(bounded<=2+1e-10));
            assert(all(P(:)>=0) && max(abs(sum(P,1)-1))<1e-10);
            fprintf(b,'%s,%d,%d,%.12g,%.12g,%.12g,%.12g,%.12g\n',id,depth,t,mean(raw), ...
                mean(bounded),mean(pred==y(I)),mean(pred==0),max(S(:)));
        end
        if exist('OCTAVE_VERSION','builtin'), fflush(b); end
    end
end
end
