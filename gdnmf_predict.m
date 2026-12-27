function [labels,scores,bounded]=gdnmf_predict(m,cols)
%GDNMF_PREDICT Transductive class predictions, without cluster rematching.
% cols are indices of observations already in X. No out-of-sample transform.
% The optional third output is the Euclidean projection of each score
% vector onto the probability simplex. Raw scores and hard IDs are unchanged.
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
if nargout>2
    assert(all(isfinite(scores(:))),'Nonfinite label scores.');
    % Translating by the column maximum preserves simplex projection.
    % Values more than one below that maximum are necessarily inactive.
    Z=max(-1,bsxfun(@minus,double(scores),double(peak)));
    A=sort(Z,1,'descend');
    tau=max(bsxfun(@rdivide,cumsum(A,1)-1,(1:size(A,1))'),[],1);
    bounded=max(0,bsxfun(@minus,Z,tau));
end
end
