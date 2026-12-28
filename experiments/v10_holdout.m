function v10_holdout(id,folder,out,seeds,profile,version)
%V10_HOLDOUT Additional reconstruction diagnostic on hidden feature entries.
% Fit ordinary GDNMF to a row-mean-filled matrix. The true missing values
% enter only the post-fit errors. This is a transductive diagnostic.
if nargin<6, version=10; end
assert(isscalar(version) && any(version==[10 11 12 13 14]));
if nargin<2, folder='data'; end
% Use only Z to choose the adaptive profile in each trial.
if nargin<5, profile='joint'; end
sync=strcmp(profile,'sync') && version>=11;
assert(sync || any(strcmp(profile,{'joint','control'})));
if nargin<3, out='v10_holdout'; end
if nargin<4, seeds=201:206; end
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
if ~exist(out,'dir'), mkdir(out); end
s=load(fullfile(folder,[id '.mat'])); X=s.X; y=s.y(:)';
n=size(X,2); K=max(y);
path=fullfile(out,[id '.csv']);
fid=fopen(path,'w'); assert(fid>=0); file=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'dataset,seed,model,hidden,observed_labels,initial,loss,mean_fill_rmse,hidden_rmse,hidden_mae');
if sync, fprintf(fid,',step1,step2,step3'); end
fprintf(fid,'\n');
for seed=seeds
    rng(151000+seed,'twister'); perm=randperm(n); J=perm(1:ceil(.1*n));
    rng(191000+seed,'twister');
    hide=rand(size(X))<.10;
    assert(any(hide(:)) && all(sum(~hide,2)>0));
    Z=X; Z(hide)=0;
    center=sum(double(Z),2)./sum(~hide,2);
    [row,~]=find(hide); Z(hide)=center(row);
    solver=version-strcmp(profile,'control');
    if solver==14
        o=gdnmf_v14_config(Z,K);
    elseif solver==13
        o=gdnmf_v13_config(Z,K);
    elseif solver==12
        o=gdnmf_v12_config(Z,K);
    elseif solver==11
        o=gdnmf_v11_config(Z,K);
    elseif solver==9
        o=gdnmf_v9_config(Z,K);
    else
        o=gdnmf_v10_config(Z,K);
    end
    o.seed=161000+seed;
    a=gdnmf_pretrain(Z,o);
    if sync
        % Choose a common path using the imputed input only.
        o.tol=0;
        if solver>=13
            [o.schedule,replay]=v11_common_steps(Z,J,y(J),K,o,a);
        else
            o.schedule=v11_common_steps(Z,J,y(J),K,o,a);
        end
    end
    names={'semi','fixed_left','fixed_right','fixed_both'};
    for j=1:4
        o.freeze_left=bitand(j-1,1)>0; o.freeze_right=bitand(j-1,2)>0;
        if sync && solver>=13
            m=replay{j}.model; H=m.params.H;
        else
            [H,m]=gdnmf_paper(Z,J,y(J),K,o,a);
        end
        if sync, assert(isequal(m.steps,o.schedule)); end
        if j==1, initial=m.history(1,:); end
        assert(isequal(initial,m.history(1,:)) && all(diff(m.history(:,1))<=0));
        M=m.params;
        prediction=((M.F*M.L{1}).^2*M.S)*m.G1+M.W*H;
        delta=double(prediction(hide))-double(X(hide));
        baseline=double(Z(hide))-double(X(hide));
        fprintf(fid,'%s,%d,%s,%d,%d,%.12g,%.12g,%.12g,%.12g,%.12g', ...
            id,seed,names{j},numel(delta),numel(J),initial(1),m.history(end,1), ...
            sqrt(mean(baseline.^2)),sqrt(mean(delta.^2)),mean(abs(delta)));
        if sync, fprintf(fid,',%.17g',m.steps); end
        fprintf(fid,'\n');
    end
    fprintf('%s held entries %d, seed %d\n',id,numel(delta),seed);
    if exist('OCTAVE_VERSION','builtin'), fflush(fid); fflush(stdout); end
end
end
