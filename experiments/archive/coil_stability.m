function coil_stability(folder,out)
% Additional masks for COIL20. Freeze the V6 fast profile across all trials.
%   addpath experiments
%   coil_stability('data','v6_checks')
% Run check_default on all five datasets for the combined summary.
if nargin<1, folder='data'; end
if nargin<2, out='v6_checks'; end
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
if ~exist(out,'dir'), mkdir(out); end
s=load(fullfile(folder,'O.mat')); X=s.X; y=s.y; n=numel(y); K=max(y);
o=gdnmf_v6_config('fast'); H0=paper_seed(X,K,'O',o);
fid=fopen(fullfile(out,'coil_stability.csv'),'w'); assert(fid>=0); closeFile=onCleanup(@()fclose(fid));
fprintf(fid,'dataset,model,seed,alpha,steps,loss,repeat,acc,nmi,purity,free_acc,free_nmi,free_purity\n');
for seed=31:50
 rng(151000+seed,'twister'); p=randperm(n); J=p(1:ceil(.1*n)); o.seed=161000+seed;
 a=gdnmf_pretrain(X,o,H0);
 for key={'seed','fast_free','fast'}
    name=key{1}; I=[]; alpha=0; steps=0; loss=nan;
    if strcmp(name,'fast'), I=J; alpha=o.alpha; end
    if strcmp(name,'seed'), H=H0;
    else
        [H,m]=gdnmf_paper(X,I,y(I),K,o,a);
        assert(all(isfinite(m.history(:))) && all(diff(m.history(:,1))<=0));
        assert(all(m.encoder_loss<=m.history(1:end-1,1)) && all(m.history(2:end,1)<=m.encoder_loss));
        loss=m.history(end,1); steps=numel(m.steps);
    end
    [sc,r]=gdnmf_evaluate(H,y,K,10,171000+seed,J,96);
    for t=1:10
        fprintf(fid,['O,%s,%d,%d,%d,%.12g,%d' repmat(',%.12g',1,6) '\n'],name,seed,alpha,steps,loss,t,r.all(t,:),r.unlabeled(t,:));
    end
    fprintf('%d %s %.4f %.4f %.4f\n',seed,name,sc);
    if exist('OCTAVE_VERSION','builtin'), fflush(fid); fflush(stdout); end
 end
end
end
