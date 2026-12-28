function v9_holdout(id,folder,out,seeds,profile,decoderOut)
%V9_HOLDOUT Additional reconstruction diagnostic on hidden feature entries.
% Fit ordinary GDNMF to a row-mean-filled matrix. The true missing values
% enter only the post-fit errors. This is a transductive diagnostic.
if nargin<2, folder='data'; end
% 'previous' keeps the identical V9 pretraining and replaces only refinement.
if nargin<5, profile='joint'; end
assert(any(strcmp(profile,{'joint','previous'})));
if nargin<3, out='v9_holdout'; end
if nargin<4, seeds=181:186; end
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
if ~exist(out,'dir'), mkdir(out); end
s=load(fullfile(folder,[id '.mat'])); X=s.X; y=s.y(:)';
n=size(X,2); K=max(y);
path=fullfile(out,[id '.csv']);
fid=fopen(path,'w'); assert(fid>=0); file=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'dataset,seed,model,hidden,observed_labels,initial,loss,mean_fill_rmse,hidden_rmse,hidden_mae\n');
% Optional extra CSV keeps primary masking results unchanged.
if nargin>=6
    if ~exist(decoderOut,'dir'), mkdir(decoderOut); end
    df=fopen(fullfile(decoderOut,[id '.csv']),'w'); assert(df>=0);
    guard=onCleanup(@()fclose(df)); %#ok<NASGU>
    fprintf(df,'dataset,seed,profile,hidden,before,after,loss,polished\n');
end
for seed=seeds
    rng(151000+seed,'twister'); perm=randperm(n); J=perm(1:ceil(.1*n));
    rng(191000+seed,'twister');
    hide=rand(size(X))<.10;
    assert(any(hide(:)) && all(sum(~hide,2)>0));
    Z=X; Z(hide)=0;
    center=sum(double(Z),2)./sum(~hide,2);
    [row,~]=find(hide); Z(hide)=center(row);
    o=gdnmf_v9_config(Z,K); o.seed=161000+seed;
    a=gdnmf_pretrain(Z,o);
    if strcmp(profile,'previous')
        o=gdnmf_v8_config(Z,K); o.seed=161000+seed; o.decay_rate=a.opts.decay_rate;
    end
    names={'semi','fixed_left','fixed_right','fixed_both'};
    for j=1:4
        o.freeze_left=bitand(j-1,1)>0; o.freeze_right=bitand(j-1,2)>0;
        [H,m]=gdnmf_paper(Z,J,y(J),K,o,a);
        if j==1, initial=m.history(1,:); end
        assert(isequal(initial,m.history(1,:)) && all(diff(m.history(:,1))<=0));
        M=m.params;
        prediction=((M.F*M.L{1}).^2*M.S)*m.G1+M.W*H;
        delta=double(prediction(hide))-double(X(hide));
        if nargin>=6 && j==1
            [W,info]=gdnmf_polish_decoder(Z,m);
            after=((M.F*M.L{1}).^2*M.S)*m.G1+W*H;
            diffW=double(after(hide))-double(X(hide));
            fprintf(df,'%s,%d,%s,%d,%.12g,%.12g,%.12g,%.12g\n', ...
                id,seed,profile,numel(delta),sqrt(mean(delta.^2)),sqrt(mean(diffW.^2)), ...
                m.history(end,1),info.loss);
        end
        baseline=double(Z(hide))-double(X(hide));
        fprintf(fid,'%s,%d,%s,%d,%d,%.12g,%.12g,%.12g,%.12g,%.12g\n', ...
            id,seed,names{j},numel(delta),numel(J),initial(1),m.history(end,1), ...
            sqrt(mean(baseline.^2)),sqrt(mean(delta.^2)),mean(abs(delta)));
    end
    fprintf('%s held entries %d, seed %d\n',id,numel(delta),seed);
    if exist('OCTAVE_VERSION','builtin'), fflush(fid); fflush(stdout); end
end
end
