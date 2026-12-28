function [a,P]=gdnmf_start(X,K,o,mode,P)
%GDNMF_START Prepare paired pretraining alternatives on the same input.
% early: start B only. late: start final H only. random: neither.
% Optional fifth argument reuses the spectral code for this X,K and width.
% Recompute after changing the values or the order of samples in X.
if nargin<4, mode='early'; end
if nargin<5, P=[]; end
validateattributes(K,{'numeric'},{'scalar','integer','>=',2,'<',size(X,2)});
assert(o.left==2 && o.right==2,'This comparison uses two layers.');
if strcmp(mode,'random')
    assert(isempty(P),'A random fit does not accept an external code.');
    a=gdnmf_pretrain(X,o);
    return
end
assert(any(strcmp(mode,{'early','late'})),'Unknown initialization mode.');
if isempty(P), P=gdnmf_spectral(X,K,o); end
k=ceil(min(size(X))*o.decay_rate); r=ceil(k*o.decay_rate);
validateattributes(P,{'numeric'},{'nonnegative','real','finite','nonsparse','size',[r,size(X,2)]});
assert(any(P(:)>0),'Expected a nonzero initial code.');
P=cast(P,o.precision);
if strcmp(mode,'early')
    % The right NMF factorizes sqrt(G1). Use squared entries in B so
    % sqrt(B) preserves distances in P up to one common scale at start.
    idx=mod(0:k-1,r)+1; count=accumarray(idx(:),1,[r 1]);
    B=bsxfun(@rdivide,P(idx,:).^2,cast(count(idx(:)),class(P)));
    B=B/(2*mean(B(:)));
    a=gdnmf_pretrain(X,o,[],B);
else
    a=gdnmf_pretrain(X,o,P);
end
end
