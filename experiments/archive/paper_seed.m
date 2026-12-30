function H=paper_seed(X,K,id,o)
%PAPER_SEED Optional feature-only V4 initializer for the final right NMF.
% This is a separate experiment. No observed labels enter this function.
b=gdnmf_v4_config(X,K,id); b.precision=o.precision; b.balance=0;
d=gdnmf_anchors(X,K,b);
H=d.H;
r=min(size(X));
for l=1:o.right, r=ceil(r*o.decay_rate); end
k=size(H,1);
if k<=r
    % Repeating rows with inverse square-root multiplicity preserves
    % all inter-column Euclidean distances without dead latent channels.
    ix=mod(0:r-1,k)+1;
    count=accumarray(ix(:),1,[k,1]);
    H=bsxfun(@rdivide,H(ix,:),cast(sqrt(count(ix(:))),class(H)));
else
    % Compress to the specified width, then translate to be nonnegative.
    Z=bsxfun(@minus,H,mean(H,2));
    [U,~,~]=svd(Z,'econ'); Z=U(:,1:r)'*Z;
    H=bsxfun(@minus,Z,min(Z,[],2));
end
if strcmp(id,'P27')
    H=H.^3;
    H=bsxfun(@rdivide,H,max(sqrt(sum(H.^2,1)),1e-12));
end
H=H+cast(1e-5,o.precision);
end
