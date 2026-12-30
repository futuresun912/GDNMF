function [out,kernel,raw]=gdnmf_filter_direction(delta,Z,local,gain,limit,kernel,raw)
%GDNMF_FILTER_DIRECTION Precondition an already transported derivative.
% Use correlations of centered codes, or local averages from the current
% reconstruction residual. Only the trial changes. No targets are added.
% The local kernel excludes self, with the identity supplied by delta.
% Include all neighbors on small problems and cap the reference dimension
% at 4096 by default. The reference indices use a private RNG stream.
% With two outputs, retain the local filter for this fit only. Reuse
% requires the same ordered sample set. Derivatives are always fresh.
% Across masks reproduce the first product (D*W)./sum(W), including
% its rounding order. The normalized kernel is only for later sweeps.
if nargin<7, raw=[]; end
if nargin<6, kernel=[]; end
if nargin<5, limit=4096; end
validateattributes(limit,{'numeric'},{'scalar','integer','finite','>=',2});
n=size(Z,2); out=delta;
if n<2 || gain==0, return; end
if isempty(kernel)
    [U,kernel,raw]=apply_filter(delta,Z,local,limit,nargout>1,nargout>2,raw);
else
    assert(local && isequal(size(kernel),[n n]) && isa(kernel,class(delta)));
    U=delta*kernel;
end
scale=norm(U,'fro');
if isfinite(scale) && scale>0
    candidate=delta+(gain*norm(delta,'fro')/scale)*U;
    if all(isfinite(candidate(:))), out=candidate; end
end
end

function [U,kernel,raw]=apply_filter(delta,Z,local,limit,retain,saveRaw,raw)
n=size(Z,2); kernel=[];
reuse=~isempty(raw);
if reuse
    assert(local && n<=min(limit,4096) && isequal(size(raw),[n n]) && isa(raw,class(delta)));
else
    Z=bsxfun(@minus,Z,mean(Z,2));
    Z=bsxfun(@rdivide,Z,max(sqrt(sum(Z.^2,1)),sqrt(realmin(class(Z)))));
end
if local
    if retain
        assert(n<=min(4096,limit),'Cannot retain a large or partial residual kernel.');
        kernel=zeros(n,n,class(delta));
    end
    if saveRaw && ~reuse, raw=zeros(n,n,class(delta)); end
    ids=1:n;
    if n>limit
        state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
        rng(431,'twister'); ids=sort(randperm(n,limit));
    end
    index=zeros(1,n); index(ids)=1:numel(ids);
    if n==numel(ids)
        if ~reuse, B=Z'; end
        A=delta;
    else
        B=Z(:,ids)'; A=delta(:,ids);
    end
    U=zeros(size(delta),class(delta));
    for first=1:256:n
        j=first:min(n,first+255);
        if reuse
            w=raw(:,j);
        else
            score=B*Z(:,j);
            k=find(index(j)>0);
            score(sub2ind(size(score),index(j(k)),k))=-Inf;
            % Cosines are bounded by one, so exp(20*cos) fits in single.
            w=exp(20*score);
            if saveRaw, raw(:,j)=w; end
        end
        divisor=sum(w,1);
        U(:,j)=bsxfun(@rdivide,A*w,divisor);
        if retain, kernel(:,j)=bsxfun(@rdivide,w,divisor); end
    end
else
    % Positive semidefinite sample metric, without an n-by-n product.
    U=(delta*Z')*Z;
end
end
