function [ACC,NMI,Purity,model,details]=GDNMF(X,Y,paras)
%GDNMF Compatibility evaluation entry point for fully labeled benchmarks.
% For actual partial labels call gdnmf_fit(X,idx,labels,K,opts) instead.
setup_gdnmf();
if nargin<3, paras=struct(); end
n=size(X,2);
if ~isvector(Y)
    assert(size(Y,2)==n && all(sum(Y==1,1)==1) && all(Y(:)==0 | Y(:)==1), ...
        'Expected a complete one-hot matrix, classes by samples.');
    [~,Y]=max(Y,[],1);
end
validateattributes(Y,{'numeric','logical'},{'vector','finite','real','numel',n});
[~,~,y]=unique(Y(:));
K=max(y);
if isfield(paras,'num_cluster')
    assert(paras.num_cluster==K,'num_cluster must match the evaluation labels.');
    paras=rmfield(paras,'num_cluster');
end
if isfield(paras,'lr')
    warning('GDNMF:legacyLR','Replacing legacy lr with block-scaled descent and backtracking.');
    paras=rmfield(paras,'lr');
end
ratio=0;
if isfield(paras,'label_ratio')
    ratio=paras.label_ratio; paras=rmfield(paras,'label_ratio');
end
validateattributes(ratio,{'numeric'},{'scalar','real','>=',0,'<=',1});
if ~isfield(paras,'seed'), paras.seed=17; end
old=rng; restore=onCleanup(@()rng(old)); %#ok<NASGU>
rng(paras.seed,'twister'); p=randperm(n);
idx=p(1:ceil(n*ratio));
[H,model]=gdnmf_fit(X,idx,y(idx),K,paras);
[sc,details]=gdnmf_evaluate(H,y,K,10,mod(paras.seed+1,2^32),model.idx);
ACC=sc(1); NMI=sc(2); Purity=sc(3);
end
