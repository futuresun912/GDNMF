function [H,m]=gdnmf_v3(X,idx,labels,K,o)
%GDNMF_V3 Graph-free, feature-adapted pretraining and Eq. (10) refinement.
% Use a full gdnmf_v3_config structure. Supply observed labels in idx order.
if nargin<5, o=gdnmf_v3_config(X,K); end
if islogical(idx)
    assert(isvector(idx) && numel(idx)==size(X,2),'Invalid label mask.');
    idx=find(idx);
end
if o.alpha==0, idx=[]; labels=[]; end
d=gdnmf_dictionary(X,K,o);
start=gdnmf_codes(d,idx,labels,o);
[H,m]=gdnmf_refine(X,start,idx,labels,K,o);
end
