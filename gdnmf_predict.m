function [labels,scores]=gdnmf_predict(m,cols)
%GDNMF_PREDICT Transductive class predictions, without cluster rematching.
% cols are indices of observations already in X. No out-of-sample transform.
n=size(m.params.H,2);
assert(~isempty(m.idx),'Class prediction requires observed training labels.');
if nargin<2, cols=1:n; end
validateattributes(cols,{'numeric'},{'vector','positive','integer','<=',n});
M=m.params;
if strcmp(M.branch,'shallow')
    scores=M.V*M.H(:,cols);
else
    scores=M.U*m.G1(:,cols);
    if strcmp(M.branch,'both'), scores=scores+M.V*M.H(:,cols); end
end
[peak,labels]=max(scores,[],1);
% A zero vector or a tie has no class-equivariant hard prediction.
labels(peak==0 | sum(bsxfun(@eq,scores,peak),1)~=1)=0;
end
