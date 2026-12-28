function check_default(id,folder,out)
% Random NMF and long refinement, with the seed and depth prefixes of paper_suite.
% From the repository root after preparing the data:
%   addpath experiments
%   for d={'Y','O','AR','C','P27'}, check_default(d{1}); end
%   coil_stability
%   % Then run python3 experiments/v6_extra.py v6_checks
% Fit two layers from the five-layer prefixes. See V5 paper_suite.
if nargin<2, folder='data'; end
if nargin<3, out='v6_checks'; end
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
if ~exist(out,'dir'), mkdir(out); end
s=load(fullfile(folder,[id '.mat'])); X=s.X; y=s.y; n=numel(y); K=max(y);
rng(151001,'twister'); p=randperm(n); J=p(1:ceil(.1*n));
o=gdnmf_v6_config(); o.seed=161001;
po=gdnmf_paper_config(); po.seed=o.seed; po.left=5; po.right=5;
a=gdnmf_pretrain(X,po);
assert(isequal(a.opts,po) && ~a.warm && isequal(a.input,X));
fid=fopen(fullfile(out,[id '.csv']),'w'); assert(fid>=0); closeFile=onCleanup(@()fclose(fid));
fprintf(fid,'dataset,model,seed,alpha,steps,loss0,loss,stop,repeat,acc,nmi,purity,free_acc,free_nmi,free_purity\n');
for key={'pre','unsup','semi'}
 name=key{1}; I=[]; alpha=0; steps=0; f=nan; g=nan; stop='frozen';
 if strcmp(name,'semi'), I=J; alpha=o.alpha; end
 if strcmp(name,'pre')
     H=a.G{2};
 else
     [H,m]=gdnmf_paper(X,I,y(I),K,o,a);
     assert(all(isfinite(m.history(:))) && all(diff(m.history(:,1))<=0));
     assert(all(m.encoder_loss<=m.history(1:end-1,1)) && all(m.history(2:end,1)<=m.encoder_loss));
     f=m.history(1,1); g=m.history(end,1); stop=m.stop; steps=numel(m.steps);
 end
 [sc,r]=gdnmf_evaluate(H,y,K,10,171001,J,96);
 for t=1:10
    fprintf(fid,['%s,%s,1,%d,%d,%.12g,%.12g,%s,%d' repmat(',%.12g',1,6) '\n'],id,name,alpha,steps,f,g,stop,t,r.all(t,:),r.unlabeled(t,:));
 end
 fprintf('%s %s %.4f %.4f %.4f %d\n',id,name,sc,steps);
 if exist('OCTAVE_VERSION','builtin'), fflush(fid); fflush(stdout); end
end
end
