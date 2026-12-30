function [H,m]=gdnmf_v2(X,idx,labels,K,o)
%GDNMF_V2 Graph-assisted GDNMF on a nonnegative features-by-samples matrix.
% Pass only observed labels in idx order. Use [] for both to fit without labels.
% Options are a complete gdnmf_config structure. To reuse a feature graph
% for many splits see gdnmf_graph, gdnmf_warm and gdnmf_refine.
if nargin<5, o=gdnmf_config(X,K); end
if islogical(idx)
    assert(isvector(idx) && numel(idx)==size(X,2),'Invalid label mask.');
    idx=find(idx);
end
if o.alpha==0, idx=[]; labels=[]; end
cache=gdnmf_graph(X,K,o);
H0=gdnmf_warm(cache,idx,labels,o);
[H,m]=gdnmf_refine(X,H0,idx,labels,K,o);
end
