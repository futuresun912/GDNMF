function v12_code_check(folder,out,ids,task)
%V12_CODE_CHECK Complement the joint study with H-only transport.
% Counterbalance the six possible run orders on six matched seeds.
if nargin<1, folder='data'; end
if nargin<2, out='code_check'; end
if nargin<3, ids={'Y','O','AR','C','P27'}; end
if nargin<4, task='all'; end
assert(any(strcmp(task,{'all','timing','factor','sync'})));
if ~exist(out,'dir'), mkdir(out); end
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
for key=ids
    id=key{1};
    s=load(fullfile(folder,[id '.mat'])); X=s.X; y=s.y(:)'; K=max(y);
    o=gdnmf_v12_config(X,K,'code');
    if any(strcmp(task,{'all','timing'})), measure(id,X,y,K,out); end
    for b={'factor','sync'}
        if ~strcmp(task,'all') && ~strcmp(task,b{1}), continue; end
        names={'semi','fixed_left','fixed_right','fixed_both'};
        if strcmp(b{1},'factor'), names=[names,{'feature','basis'}]; end
        gdnmf_paired_trials(id,X,y,K,o,out,241:246,b{1},names);
    end
end
end

function measure(id,X,y,K,out)
fid=fopen(fullfile(out,[id '.csv']),'w'); assert(fid>=0);
file=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'dataset,seed,profile,position,initial,loss,cpu,wall\n');
order=perms(1:3); names={'v11','joint','code'};
options={gdnmf_v11_config(X,K),gdnmf_v12_config(X,K),gdnmf_v12_config(X,K,'code')};
n=numel(y);
for t=0:6
    seed=240+max(t,1); rng(151000+seed,'twister'); perm=randperm(n);
    J=perm(1:ceil(.1*n)); L=y(J);
    for k=1:3
        j=order(max(1,t),k);
        o=options{j}; o.seed=161000+seed;
        start=cputime; timer=tic;
        a=gdnmf_pretrain(X,o);
        [~,m]=gdnmf_paper(X,J,L,K,o,a);
        wall=toc(timer); cpu=cputime-start;
        if t>0
            fprintf(fid,'%s,%d,%s,%d,%.12g,%.12g,%.12g,%.12g\n', ...
                id,seed,names{j},k,m.history(1,1),m.history(end,1),cpu,wall);
        end
        clear a m
    end
    if exist('OCTAVE_VERSION','builtin'), fflush(fid); end
end
end
