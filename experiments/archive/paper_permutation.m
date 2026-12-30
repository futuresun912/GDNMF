function paper_permutation(folder,out)
%PAPER_PERMUTATION Diagnostic on the optional CMUPIE initial coefficients.
% Reorder the images before feature extraction. With the same representation
% and k-means RNG, permuting evaluation labels must leave predictions intact.
if nargin<1, folder='data'; end
if nargin<2, out='paper_permutation.csv'; end
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
s=load(fullfile(folder,'P27.mat')); n=numel(s.y); K=max(s.y);
rng(95871,'twister'); p=randperm(n); v=randperm(n);
H=paper_seed(s.X(:,p),K,'P27',gdnmf_paper_config());
[~,a,z]=gdnmf_evaluate(H,s.y(p),K,10,171001,[],96);
[~,b,z2]=gdnmf_evaluate(H,s.y(v),K,10,171001,[],96);
assert(isequal(z,z2),'Cluster assignment changed with evaluation labels.');
fid=fopen(out,'w'); assert(fid>=0); closeFile=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'repeat,acc,nmi,purity,permuted_acc,permuted_nmi,permuted_purity,changed\n');
for t=1:10
    fprintf(fid,['%d' repmat(',%.12g',1,6) ',%d\n'],t,a.all(t,:),b.all(t,:),nnz(z(:,t)~=z2(:,t)));
end
end
