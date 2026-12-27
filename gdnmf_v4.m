function [H,m]=gdnmf_v4(X,idx,labels,K,o)
%GDNMF_V4 Joint nonnegative refinement with label-invariant initialization.
% Labels are compact (one per observed index), numbered from 1 to K.
if nargin<5, o=gdnmf_v4_config(X,K); end
if islogical(idx)
    assert(isvector(idx) && numel(idx)==size(X,2),'Invalid label mask.');
    idx=find(idx);
end
if o.alpha==0, idx=[]; labels=[]; end
d=gdnmf_anchors(X,K,o);
H0=gdnmf_codes(d,idx,labels,o);
[H,m]=gdnmf_refine(X,H0,idx,labels,K,o);
end
