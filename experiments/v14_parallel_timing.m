function v14_parallel_timing(id,folder,out)
%V14_PARALLEL_TIMING Follow-up on the no-prediction control.
% Alternate the two execution orders after warming both configurations.
if nargin<2, folder='data'; end
if nargin<3, out='parallel_timing'; end
if ~exist(out,'dir'), mkdir(out); end
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
s=load(fullfile(folder,[id '.mat'])); X=s.X; y=s.y(:)'; K=max(y); n=numel(y);
options={gdnmf_v13_config(X,K),gdnmf_v14_config(X,K,'parallel')};
names={'v13','parallel'}; models={'unsup','semi'};
fid=fopen(fullfile(out,[id '.csv']),'w'); assert(fid>=0);
file=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'dataset,seed,profile,position,model,initial,loss,pre_cpu,fit_cpu,pre_wall,fit_wall\n');
for t=0:6
    seed=320+max(1,t);
    rng(151000+seed,'twister'); perm=randperm(n); J=perm(1:ceil(.1*n)); labels=y(J);
    for k=1:2
        j=1+mod(t+k,2);
        o=options{j}; o.seed=161000+seed;
        ts=cputime; timer=tic;
        a=gdnmf_pretrain(X,o);
        wall=toc(timer); cpu=cputime-ts;
        for b=1:2
            I=J; L=labels;
            if b==1, I=[]; L=[]; end
            ts=cputime; timer=tic;
            [~,m]=gdnmf_paper(X,I,L,K,o,a);
            fit=toc(timer); fitCPU=cputime-ts;
            assert(numel(m.steps)==3 && all(diff(m.history(:,1))<=0));
            if t>0
                fprintf(fid,['%s,%d,%s,%d,%s' repmat(',%.12g',1,6) '\n'],...
                    id,seed,names{j},k,models{b},m.history(1,1),m.history(end,1),cpu,fitCPU,wall,fit);
            end
            clear m
        end
        clear a
    end
    if exist('OCTAVE_VERSION','builtin'), fflush(fid); end
end
end
