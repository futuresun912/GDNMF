function delta=gdnmf_transfer(H,idx,v,beta,block)
%GDNMF_TRANSFER Mix observed gradient columns in the current latent space.
% A Gaussian kernel on unit columns becomes a stabilized softmax of
% cosine similarities. No pairwise graph or spectral embedding is stored.
% Recompute at the current iterate. Apply the usual full-loss safeguard.
if nargin<5, block=256; end
validateattributes(beta,{'numeric'},{'real','finite','scalar','positive'});
validateattributes(block,{'numeric'},{'real','finite','scalar','positive','integer'});
assert(~isempty(idx) && size(v,2)==numel(idx) && size(v,1)==size(H,1));
C=bsxfun(@rdivide,H,max(sqrt(sum(H.^2,1)),1e-8));
v=bsxfun(@minus,v,mean(v,1));
delta=zeros(size(H),class(H)); L=C(:,idx)';
for k=1:block:size(H,2)
    j=k:min(size(H,2),k+block-1);
    A=L*C(:,j);
    weights=exp(beta*bsxfun(@minus,A,max(A,[],1)));
    weights=bsxfun(@rdivide,weights,sum(weights,1));
    delta(:,j)=v*weights;
end
end
