function delta=gdnmf_transfer(H,idx,v,beta,block,deep,weight,pool,stream,extra)
%GDNMF_TRANSFER Mix observed gradient columns in the current latent space.
% A Gaussian kernel on unit columns becomes a stabilized softmax of
% cosine similarities. No pairwise graph or spectral embedding is stored.
% Recompute at the current iterate. Apply the usual full-loss safeguard.
% Optionally mix cosine similarities from the two separately scaled
% views. Only the q observed columns are ever used as reference points.
% extra is the first transform response, fixed across sweeps. Reuse
% q-by-n logits when affordable, otherwise compute one block at a time.
if nargin<10, extra=[]; end
if nargin<9, stream=false; end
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
% For bounded logits a common shift can replace the column maxima.
% Shifting [0,150] by 75 also avoids subnormal single exponentials.
% The softmax denominator commutes with left multiplication by v.
% Keep the stabilized path for grouped, extreme or unbounded cases.
if ~isempty(extra)
    % The additional logits can have either sign. Use stable softmax.
    stream=false;
    assert(isempty(pool),'Response views require unpooled labels.');
end
shift=0;
if stream
    stream=isempty(pool) && beta<=150;
    if stream && beta>35
        stream=all(H(:)>=0) && (weight==0 || all(deep(:)>=0));
        shift=.5;
    end
    if stream
        % Bound exp(75) * q * max(abs(v)) below single overflow,
        % and retain a normal-scale numerator for small derivatives.
        peak=double(max(abs(v(:))));
        stream=peak>=1e-4 && numel(idx)*max(1,peak)<=1e5;
    end
end
for k=1:block:size(H,2)
    j=k:min(size(H,2),k+block-1);
    A=L*C(:,j);
    if weight>0, A=(1-weight)*A+weight*(R*deep(:,j)); end
    if stream
        weights=exp(beta*(A-shift));
        delta(:,j)=bsxfun(@rdivide,v*weights,sum(weights,1));
    else
        if isempty(extra)
            weights=exp(beta*bsxfun(@minus,A,max(A,[],1)));
        else
            A=beta*A;
            if iscell(extra)
                for i=1:numel(extra)
                    z=extra{i};
                    A=A+z(:,idx)'*z(:,j);
                end
            else
                A=A+extra(:,j);
            end
            weights=exp(bsxfun(@minus,A,max(A,[],1)));
        end
        if ~isempty(pool), weights=bsxfun(@times,weights,counts); end
        weights=bsxfun(@rdivide,weights,sum(weights,1));
        delta(:,j)=v*weights;
    end
end
end
