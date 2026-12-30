function [H,m]=gdnmf_v4(X,idx,labels,K,o)
%GDNMF_V4 Joint nonnegative refinement with label-invariant initialization.
% Labels are compact (one per observed index), numbered from 1 to K.
% Pass matching cell arrays of indices and labels to reuse one dictionary.
% The returned cells retain the input shape. Each fit starts independently.
if nargin<5, o=gdnmf_v4_config(X,K); end
batch=iscell(idx);
if batch
    assert(iscell(labels) && isequal(size(idx),size(labels)) && ~isempty(idx), ...
        'Expected nonempty matching cell arrays of masks and labels.');
else
    idx={idx}; labels={labels};
end
H=cell(size(idx)); if nargout>1, m=cell(size(idx)); end
d=gdnmf_anchors(X,K,o);
for i=1:numel(idx)
    J=idx{i}; y=labels{i};
    if islogical(J)
        assert(isvector(J) && numel(J)==size(X,2),'Invalid label mask.');
        J=find(J);
    end
    if o.alpha==0, J=[]; y=[]; end
    H0=gdnmf_codes(d,J,y,o);
    if nargout>1
        [H{i},m{i}]=gdnmf_refine(X,H0,J,y,K,o);
    else
        H{i}=gdnmf_refine(X,H0,J,y,K,o);
    end
end
if ~batch
    H=H{1};
    if nargout>1, m=m{1}; end
end
end
