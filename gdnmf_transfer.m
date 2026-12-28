function delta=gdnmf_transfer(H,idx,v,beta,block,deep,weight,pool)
%GDNMF_TRANSFER Mix observed gradient columns in the current latent space.
% A Gaussian kernel on unit columns becomes a stabilized softmax of
% cosine similarities. No pairwise graph or spectral embedding is stored.
% Recompute at the current iterate. Apply the usual full-loss safeguard.
% Optionally mix cosine similarities from the two separately scaled
% views. Only the q observed columns are ever used as reference points.
if nargin<8, pool=[]; end
if nargin<5, block=256; end
if nargin<6
    weight=0;
else
    assert(nargin>=7,'Supply both the second view and its weight.');
    validateattributes(weight,{'numeric'},{'real','finite','scalar','>=',0,'<=',1});
    if weight>0
        assert(size(deep,2)==size(H,2) && isa(deep,class(H)),'Incompatible deep view.');
        deep=bsxfun(@rdivide,deep,max(sqrt(sum(deep.^2,1)),1e-8));
        R=deep(:,idx)';
    end
end
validateattributes(beta,{'numeric'},{'real','finite','scalar','positive'});
validateattributes(block,{'numeric'},{'real','finite','scalar','positive','integer'});
assert(~isempty(idx) && size(v,2)==numel(idx) && size(v,1)==size(H,1));
C=bsxfun(@rdivide,H,max(sqrt(sum(H.^2,1)),1e-8));
v=bsxfun(@minus,v,mean(v,1));
delta=zeros(size(H),class(H)); L=C(:,idx)';
if ~isempty(pool)
    % The representative uses the mean logits and the mean gradient.
    % Multiply by multiplicity after exponentiation. This is exact for
    % identical reference vectors, even when their gradients differ.
    P=pool.average;
    assert(size(P,1)==numel(idx) && size(P,2)==numel(pool.counts));
    L=cast(P'*double(L),class(H));
    if weight>0, R=cast(P'*double(R),class(H)); end
    v=cast(double(v)*P,class(H));
    counts=cast(pool.counts,class(H));
end
for k=1:block:size(H,2)
    j=k:min(size(H,2),k+block-1);
    A=L*C(:,j);
    if weight>0, A=(1-weight)*A+weight*(R*deep(:,j)); end
    weights=exp(beta*bsxfun(@minus,A,max(A,[],1)));
    if ~isempty(pool), weights=bsxfun(@times,weights,counts); end
    weights=bsxfun(@rdivide,weights,sum(weights,1));
    delta(:,j)=v*weights;
end
end
